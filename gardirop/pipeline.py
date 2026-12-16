"""Tek fotoğraf için uçtan uca işlem: backend worker'ının ve Gradio demosunun çağırdığı tek giriş noktası.

    from gardirop.pipeline import Pipeline
    p = Pipeline(ayar_dosyasi="ayarlar.json")
    sonuc = p.foto_isle(bayt_veya_yol, dosya_adi="09-05-2022.heic")
    for parca in sonuc["parcalar"]:
        kiyafet_id, mesafe = eslestir(parca["vektor"], adaylar, p.ayar.esik)

Çıktı yalnızca JSON'a çevrilebilir tiplerden oluşur (kesit görseli PNG baytı olarak, istenirse).
"""
import io
import os
import time

import numpy as np

from .ayarlar import Ayarlar, GIYSI, KATEGORI_ADI
from .embed import embedder_olustur
from .segment import filtre_ayarlardan, filtrele, kesit, segmenter_olustur
from .siniflandir import (TurSiniflandirici, renk_metin_vektorleri, renk_tahmin, tur_metin_vektorleri,
                          zero_shot_tur, IZINLI)
from .veri import foto_yukle, tarih_oku


class Pipeline:
    def __init__(self, ayar=None, ayar_dosyasi=None):
        self.ayar = ayar or Ayarlar.yukle(ayar_dosyasi)
        a = self.ayar
        self.seg = segmenter_olustur(a.segmenter, a.cihaz)
        self.emb = embedder_olustur(a.embedder, a.cihaz)
        self.tur = TurSiniflandirici.yukle(a.tur_modeli_yolu) if a.tur_modeli_yolu and os.path.exists(
            a.tur_modeli_yolu) else None
        self.tur_metin = tur_metin_vektorleri(self.emb) if getattr(self.emb, "metin_destegi", False) else None
        self.renk_metin = renk_metin_vektorleri(self.emb) if getattr(self.emb, "metin_destegi", False) else None
        from .oneri import stil_vektorleri
        self.stil_metin = stil_vektorleri(self.emb) if getattr(self.emb, "metin_destegi", False) else None

    @property
    def vektor_boyutu(self):
        """pgvector sütun boyutu için (FashionCLIP 512, SigLIP/DINOv2 768)."""
        from PIL import Image
        return int(self.emb.gorsel([Image.new("RGB", (64, 64), "white")]).shape[1])

    def foto_isle(self, kaynak, dosya_adi=None, tarih=None, kesit_png=True, aksesuar=False):
        sure = {}
        t0 = time.perf_counter()
        img = foto_yukle(kaynak, self.ayar.max_kenar)
        if tarih is None:
            ham = None
            try:
                from PIL import Image
                ham = kaynak if isinstance(kaynak, Image.Image) else None
            except Exception:
                pass
            tarih = tarih_oku(dosya_adi if isinstance(dosya_adi, str) else (kaynak if isinstance(kaynak, str) else None), ham)
        t1 = time.perf_counter()
        parcalar = filtrele(self.seg(img), **filtre_ayarlardan(self.ayar))
        if not aksesuar:
            parcalar = [p for p in parcalar if p.kategori in GIYSI]
        t2 = time.perf_counter()
        kesitler = [kesit(img, p.maske) for p in parcalar]
        sec = [i for i, k in enumerate(kesitler) if k is not None]
        parcalar, kesitler = [parcalar[i] for i in sec], [kesitler[i] for i in sec]
        V = self.emb.gorsel(kesitler) if kesitler else np.zeros((0, 1))
        t3 = time.perf_counter()
        anak = [p.kategori for p in parcalar]
        if len(parcalar) == 0:
            turler, renkler = [], []
        elif self.tur is not None:
            turler = self.tur.tahmin(V, anak)
        elif self.tur_metin is not None:
            turler = zero_shot_tur(V, self.tur_metin, anak)
        else:
            turler = [None] * len(parcalar)
        turler = [t if p.kategori in IZINLI else None for t, p in zip(turler, parcalar)]
        renkler = renk_tahmin(V, self.renk_metin) if (self.renk_metin is not None and len(parcalar)) else [None] * len(parcalar)
        from .oneri import stil_tahmin
        stiller = stil_tahmin(V, self.stil_metin) if (self.stil_metin is not None and len(parcalar)) else [None] * len(parcalar)
        sure.update(yukleme=(t1 - t0) * 1000, segmentasyon=(t2 - t1) * 1000, parmak_izi=(t3 - t2) * 1000)
        out = []
        for p, k, v, tr, rn, st in zip(parcalar, kesitler, V, turler, renkler, stiller):
            d = {"kategori": p.kategori, "kategori_adi": KATEGORI_ADI.get(p.kategori, p.kategori), "tur": tr,
                 "renk": rn, "stil": st, "guven": round(p.guven, 4), "alan": round(p.alan, 4),
                 "vektor": [float(x) for x in v]}
            if kesit_png:
                b = io.BytesIO()
                k.save(b, format="PNG")
                d["kesit_png"] = b.getvalue()
            out.append(d)
        return {"tarih": tarih.isoformat() if tarih else None, "parcalar": out,
                "sure_ms": {k: round(v, 1) for k, v in sure.items()},
                "model": {"segmenter": self.ayar.segmenter, "embedder": self.ayar.embedder}}
