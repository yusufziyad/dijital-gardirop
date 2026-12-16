"""Tüm ayarlanabilir değerler tek yerde.

Benchmark sonucunda model ya da eşik değişirse yalnızca bu dosya (ya da worker'daki ortam değişkenleri)
değişir; worker ve demo kodu aynı kalır.
"""
from dataclasses import dataclass, field, asdict
import json
import os

KATEGORILER = ["dis", "ust", "alt", "elbise", "ayakkabi", "canta", "sapka", "atki", "gozluk", "kemer"]
KATEGORI_ADI = {"dis": "Dış giyim", "ust": "Üst", "alt": "Alt", "elbise": "Elbise", "ayakkabi": "Ayakkabı",
                "canta": "Çanta", "sapka": "Şapka", "atki": "Atkı", "gozluk": "Gözlük", "kemer": "Kemer"}
GIYSI = ("dis", "ust", "alt", "elbise")


@dataclass
class Ayarlar:
    segmenter: str = "segformer"
    embedder: str = "marqo_siglip"
    cihaz: str = "auto"
    max_kenar: int = 1024

    min_alan: float = -1.0
    min_guven: float = -1.0
    elbise_kurali: bool = True
    tek_parca: bool = True

    esik: float = 0.15
    eslestirme_modu: str = "ortalama"

    agirlik_kullanim: float = 0.45
    agirlik_maliyet: float = 0.12
    agirlik_malzeme: float = 0.43
    hedef_aylik_giyim: float = 2.0
    giyim_basi_maliyet_ref: float = 200.0

    tur_modeli_yolu: str = ""

    def kaydet(self, yol):
        with open(yol, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def yukle(cls, yol=None):
        """JSON dosyasından (varsa) ve GARDIROP_* ortam değişkenlerinden ayar okur."""
        a = cls()
        if yol and os.path.exists(yol):
            with open(yol, encoding="utf-8") as f:
                for k, v in json.load(f).items():
                    if hasattr(a, k):
                        setattr(a, k, v)
        for k in asdict(a):
            env = os.environ.get("GARDIROP_" + k.upper())
            if env is not None:
                tip = type(getattr(a, k))
                setattr(a, k, env.lower() in ("1", "true", "evet") if tip is bool else tip(env))
        return a
