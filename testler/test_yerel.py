"""Model gerektirmeyen modüllerin testi.

Çalıştırma: python testler/test_yerel.py
"""
import os
import sys
from datetime import date

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
from gardirop import ArtimliEslestirici, eslestir, toplu_kumele, parca_skoru, tarih_oku, Ayarlar
from gardirop.segment import Parca, filtrele, df2_kategori, gdino_kategori, nms, kesit
from gardirop.siniflandir import isimden_tur, df_turu, TurSiniflandirici, zero_shot_tur, TURLER
from gardirop.degerlendir import (cevap_anahtari_yukle, seg_metrikleri, eslestirme_metrikleri, recall_at_1,
                                  esik_ayarla, gt_kimligi)

assert tarih_oku("31-07-2022_3.heic") == date(2022, 7, 31)
assert tarih_oku("/x/y/05-01-2023_1.jpg") == date(2023, 1, 5)
assert tarih_oku("foto_2024-02-29.jpg") == date(2024, 2, 29)
assert tarih_oku("abc.jpg") is None

def P(k, alan, g=0.9):
    m = np.zeros((100, 100), bool); m.flat[: int(alan * 10000)] = True
    return Parca(k, m, g)
ham = [P("ust", 0.30), P("ust", 0.01), P("alt", 0.25), P("elbise", 0.05, 0.7), P("elbise", 0.02, 0.3), P("canta", 0.004)]
assert sorted(x.kategori for x in filtrele(ham)) == ["alt", "canta", "elbise", "ust"]
assert sorted(x.kategori for x in filtrele(ham, min_alan=0.015)) == ["alt", "elbise", "ust"]
assert sorted(x.kategori for x in filtrele(ham, 0.015, 0.5, elbise_kurali=True)) == ["alt", "ust"]
assert max((x for x in filtrele(ham) if x.kategori == "ust"), key=lambda x: x.alan).alan == 0.30

assert [df2_kategori(x) for x in ["short_sleeved_shirt", "long_sleeved_outwear", "shorts", "trousers", "skirt",
                                  "vest_dress", "sling", "short sleeve top"]] == \
       ["ust", "dis", "alt", "alt", "alt", "elbise", "ust", "ust"]
assert [gdino_kategori(x) for x in ["jacket", "t - shirt", "jeans", "dress", "coat", "sweater", ""]] == \
       ["dis", "ust", "alt", "elbise", "dis", "ust", None]
assert nms([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]], [0.9, 0.8, 0.7], ["ust", "ust", "dis"]) == [0, 2]

from PIL import Image
img = Image.new("RGB", (20, 20), (10, 20, 30)); m = np.zeros((20, 20), bool); m[5:10, 2:8] = True
k = kesit(img, m); assert k.size == (6, 5)

rng = np.random.default_rng(0)
def n(v): return v / np.linalg.norm(v)
a, b = n(rng.normal(size=16)), n(rng.normal(size=16))
assert eslestir(a, [], 0.2) == (None, None)
kid, d = eslestir(n(a + 0.05 * rng.normal(size=16)), [("A", a), ("B", b)], 0.2); assert kid == "A"
es = ArtimliEslestirici(0.2)
ids = [es.ekle("ust", n(v + 0.05 * rng.normal(size=16)))[0] for v in [a, b, a, a, b]]
assert ids[0] == ids[2] == ids[3] and ids[1] == ids[4] and ids[0] != ids[1]
es2 = ArtimliEslestirici(0.2, "merkez")
assert len({es2.ekle("alt", n(v + 0.05 * rng.normal(size=16)))[0] for v in [a, a, b]}) == 2
E = np.stack([n(v + 0.05 * rng.normal(size=16)) for v in [a, a, b, b, b]])
for y in ["average", "complete", "single", "dbscan"]:
    l = toplu_kumele(E, 0.2, y); assert l[0] == l[1] and l[2] == l[3] == l[4] and l[0] != l[2], y

s = parca_skoru(1, 1000, "akrilik", 60)
assert (s["kullanim"], s["maliyet"], s["malzeme"]) == (25, 17, 56), s
print("skor örneği:", s)

GT = cevap_anahtari_yukle(os.path.join(KOK, "veri", "cevap_anahtari.csv"))
assert len(GT) == 69
adlar = {v for r in GT.values() for v in (r["dis"], r["ust"], r["alt"]) if v}
eksik = sorted(a for a in adlar if isimden_tur(a) is None)
assert not eksik, eksik
from collections import Counter
print("tür dağılımı:", Counter(isimden_tur(a) for a in adlar))
r = GT["16-08-2024"]
assert gt_kimligi("ust", r, False) is None and gt_kimligi("ust", r, True) == "beyaz_tisort"
assert gt_kimligi("dis", r, True) == "yesil_cizgili_gomlek" and gt_kimligi("alt", r, False) == "acik_mavi_kot"
assert df_turu("tees_tanks") == "Tişört/Atlet" and df_turu("denim") == "Kot" and df_turu("jackets_coats") == "Ceket/Mont"

mukemmel = {k: (["dis"] if r["dis"] else []) + (["ust"] if r["ust"] else []) + (["alt"] if r["alt"] else []) for k, r in GT.items()}
m = seg_metrikleri(mukemmel, GT); assert m["kesinlik"] == m["duyarlilik"] == m["katman_ayirma"] == 1.0
tek = {k: (["ust"] if (r["dis"] or r["ust"]) else []) + (["alt"] if r["alt"] else []) + ["elbise"] for k, r in GT.items()}
m2 = seg_metrikleri(tek, GT); assert m2["katman_ayirma"] == 0 and m2["elbise_yanlis"] == 69
print("segmentasyon metrik örneği (tek katman + her fotoğrafta elbise):", {k: round(v, 3) for k, v in m2.items()})

kim = ["x", "x", "y", "y", "z"]; tar = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 5)]
mm = eslestirme_metrikleri(kim, ["a", "a", "b", "b", "c"], tar); assert mm["ARI"] == 1.0 and mm["MAE"] == 0
mm = eslestirme_metrikleri(kim, ["a", "b", "c", "c", "d"], tar); assert mm["MAE"] == 1 / 3
r1, n1 = recall_at_1(np.stack([a, a, b, b, n(a + b)]), ["x", "x", "y", "y", "z"], [1, 2, 3, 4, 5], ["u"] * 5)
assert r1 == 1.0 and n1 == 4
kimlikler = [i // 2 for i in range(40)]
base = [n(rng.normal(size=32)) for _ in range(20)]
E2 = np.stack([n(base[i // 2] + 0.15 * rng.normal(size=32)) for i in range(40)])
es = esik_ayarla(E2, kimlikler, ["ust"] * 40); assert es["F1"] > 0.9, es
print("eşik ayarı örneği:", es)

X = np.stack([n(rng.normal(size=8)) for _ in range(60)]); y = [TURLER[i % 10] for i in range(60)]
t = TurSiniflandirici().egit(X, y)
p = t.tahmin(X[:5], ["alt"] * 5); assert all(x in ["Kot", "Pantolon/Tayt", "Şort", "Etek"] for x in p)
assert zero_shot_tur(X[:2], np.stack([n(rng.normal(size=8)) for _ in TURLER]), ["elbise", "elbise"]) == ["Elbise/Tulum"] * 2

import os, tempfile
a = Ayarlar(embedder="dinov2", esik=0.21); f = os.path.join(tempfile.mkdtemp(), "a.json"); a.kaydet(f)
os.environ["GARDIROP_ESIK"] = "0.25"; b = Ayarlar.yukle(f); assert b.embedder == "dinov2" and b.esik == 0.25
from gardirop.segment import filtre_ayarlardan
from gardirop.eslestir import eslestir_ortalama
from gardirop.degerlendir import kesitleri_esle, uctan_uca, kullanici_simule_esik
from gardirop.oneri import kombin_oner, az_giyilenler, renk_uyumu
del os.environ["GARDIROP_ESIK"]
f = filtre_ayarlardan(Ayarlar(segmenter="gdino_sam")); assert f["min_guven"] == 0.0 and f["min_alan"] == 0.003
f = filtre_ayarlardan(Ayarlar(segmenter="segformer", min_alan=0.02)); assert f["min_guven"] == 0.5 and f["min_alan"] == 0.02

A = np.array([1.0, 0.0]); C = np.array([0.0, 1.0]); Bv = n(A + C)
adaylar = [("k1", A), ("k1", Bv)]
assert eslestir(C, adaylar, 0.35)[0] == "k1"
assert eslestir_ortalama(C, adaylar, 0.35)[0] is None
es = ArtimliEslestirici(0.35, "en_yakin_uye"); assert len({es.ekle("u", v)[0] for v in [A, Bv, C]}) == 1
es = ArtimliEslestirici(0.35, "ortalama"); assert len({es.ekle("u", v)[0] for v in [A, Bv, C]}) == 2

r = GT["13-02-2025"]
assert kesitleri_esle(["ust"], r) == [("turuncu_sisme_mont", True)]
assert kesitleri_esle(["dis", "ust", "ayakkabi"], r) == [("turuncu_sisme_mont", False), ("lacivert_desenli_kazak", False), (None, False)]
assert kesitleri_esle(["alt"], GT["22-05-2022"]) == [("siyah_sort", False)]

kes, lab = [], []
for kok, r in GT.items():
    for k in ("dis", "ust", "alt"):
        if r[k]:
            kes.append({"kimlik": r[k], "tarih": r["tarih"]}); lab.append(r[k])
u = uctan_uca(kes, lab, GT); assert u["MAE"] == 0 and u["bulunan_orani"] == 1 and u["kiyafet"] == 60, u["kiyafet"]
kes2 = [x for x, l in zip(kes, lab)]
gizli = {r["ust"] for r in GT.values() if r["dis"] and r["ust"]}
u2 = uctan_uca([x if x["kimlik"] not in gizli or any(GT[k]["ust"] == x["kimlik"] and not GT[k]["dis"] for k in GT) else {"kimlik": None, "tarih": x["tarih"]} for x in kes2], lab, GT)
assert u2["bulunan_orani"] < 1
print("uçtan uca (iç katman kaybı örneği):", {k: round(v, 3) for k, v in u2.items() if isinstance(v, float)})

kim = [i // 2 for i in range(200)]
base = [n(rng.normal(size=32)) for _ in range(100)]
E3 = np.stack([n(base[i // 2] + 0.12 * rng.normal(size=32)) for i in range(200)])
fn = lambda Es, ks, t: toplu_kumele(Es, t, "average")
sim = kullanici_simule_esik(E3, kim, ["u"] * 200, fn, np.round(np.arange(0.05, 0.8, 0.05), 2), n_kullanici=5, kiyafet=20)
assert sim["ARI_deepfashion"] > 0.9, sim
print("simülasyon eşiği:", sim["esik"], round(sim["ARI_deepfashion"], 3))

G = [{"id": "u1", "grup": "ust", "renk": "turuncu", "stil": "günlük", "giyilme": 1},
     {"id": "a1", "grup": "alt", "renk": "bej", "stil": "günlük", "giyilme": 8},
     {"id": "a2", "grup": "alt", "renk": "turuncu", "stil": "spor", "giyilme": 1},
     {"id": "a3", "grup": "alt", "renk": "mavi", "stil": "resmi", "giyilme": 3}]
o = kombin_oner(G, "u1", birlikte={frozenset(("u1", "a1"))})
assert o[0]["es_id"] == "a1" and "daha önce birlikte giydin" in o[0]["gerekce"], o
assert az_giyilenler(G) == ["u1", "a2"] or az_giyilenler(G) == ["a2", "u1"]
assert renk_uyumu("turuncu", "turuncu") == 0.5 and renk_uyumu("siyah", "turuncu") == 1.0
print("kombin örneği:", o)
print("TÜM TESTLER GEÇTİ")
