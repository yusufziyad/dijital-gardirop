"""Rapordaki eşleştirme sonuçlarını kayıtlı vektörlerden yeniden hesaplar (Tablo 42 ve 45).

Çalıştırma: python testler/test_sonuclar.py
"""
import csv
import os
import sys
from datetime import date

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from gardirop import ArtimliEslestirici, toplu_kumele
from gardirop.degerlendir import cevap_anahtari_yukle, eslestirme_metrikleri, uctan_uca

GT = cevap_anahtari_yukle(os.path.join(KOK, "veri", "cevap_anahtari.csv"))
VEKTOR = np.load(os.path.join(KOK, "sonuclar", "02_final", "vektorler.npz"))
with open(os.path.join(KOK, "sonuclar", "02_final", "kesitler.csv"), encoding="utf-8") as f:
    SATIRLAR = list(csv.DictReader(f))


def oku(sistem):
    K = [dict(x, tarih=date.fromisoformat(x["tarih"]), karisik=x["karisik"] == "True")
         for x in SATIRLAR if x["sistem"] == sistem]
    E = VEKTOR[f"E_{sistem}"]
    assert len(K) == len(E)
    return K, E


def toplu(K, E, esik, yontem):
    etiket = [None] * len(K)
    for g in {x["grup"] for x in K}:
        ix = [i for i, x in enumerate(K) if x["grup"] == g]
        for i, e in zip(ix, toplu_kumele(E[ix], esik, yontem)):
            etiket[i] = f"{g}:{e}"
    return etiket


def artimli(K, E, esik, mod):
    es = ArtimliEslestirici(esik, mod)
    etiket = [None] * len(K)
    for i in sorted(range(len(K)), key=lambda i: (K[i]["tarih"], K[i]["foto"])):
        etiket[i] = f"{K[i]['grup']}:{es.ekle(K[i]['grup'], E[i])[0]}"
    return etiket


def kontrol(ad, K, etiket, hata, ari):
    u = uctan_uca(K, etiket, GT)
    ix = [i for i, x in enumerate(K) if x["kimlik"] and not x["karisik"]]
    c = eslestirme_metrikleri([K[i]["kimlik"] for i in ix], [etiket[i] for i in ix], [K[i]["tarih"] for i in ix])
    print(f"{ad:32s} giyilme hatası {u['MAE']:.2f}   ARI {c['ARI']:.3f}")
    assert abs(u["MAE"] - hata) < 0.006 and abs(c["ARI"] - ari) < 0.0006, (ad, u["MAE"], c["ARI"])


print("Tablo 42: segmentasyon modelleri (toplu average, eşik 0,15)")
for sistem, hata, ari in [("segformer", 1.42, 0.438), ("yolo_df2", 2.63, 0.363), ("gdino_sam", 1.70, 0.341)]:
    K, E = oku(sistem)
    kontrol(sistem, K, toplu(K, E, 0.15, "average"), hata, ari)

print("\nTablo 45: eşleştirme yöntemleri")
K, E = oku("segformer")
kontrol("toplu average", K, toplu(K, E, 0.14, "average"), 1.33, 0.435)
kontrol("toplu complete", K, toplu(K, E, 0.15, "complete"), 1.22, 0.292)
kontrol("artımlı ortalama (final)", K, artimli(K, E, 0.13, "ortalama"), 1.22, 0.402)
kontrol("artımlı en yakın görünüm", K, artimli(K, E, 0.12, "en_yakin_uye"), 1.68, 0.386)
kontrol("artımlı merkez", K, artimli(K, E, 0.12, "merkez"), 1.98, 0.425)
print("\nBütün değerler rapordakiyle aynı.")
