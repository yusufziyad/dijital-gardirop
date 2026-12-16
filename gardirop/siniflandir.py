"""Kıyafet türü ve rengi.

İki seviyeli sınıflandırma:
  1) Ana kategori segmentasyon modelinden gelir (ust / alt / elbise / dis ...).
  2) İnce tür, parmak izinin üstünde eğitilen lojistik regresyonla (linear probe) bulunur;
     seçim yalnızca ana kategorinin izin verdiği türler arasından yapılır (hiyerarşi).
Renk, metin anlayan modellerde zero-shot (resmi renk adlarıyla karşılaştırma) ile bulunur.
"""
import re

import numpy as np

TURLER = ["Tişört/Atlet", "Gömlek/Bluz", "Kazak/Hırka", "Sweatshirt", "Ceket/Mont",
          "Kot", "Pantolon/Tayt", "Şort", "Etek", "Elbise/Tulum"]
TUR_ANA = {"Tişört/Atlet": "ust", "Gömlek/Bluz": "ust", "Kazak/Hırka": "ust", "Sweatshirt": "ust",
           "Ceket/Mont": "ust", "Kot": "alt", "Pantolon/Tayt": "alt", "Şort": "alt", "Etek": "alt",
           "Elbise/Tulum": "elbise"}
IZINLI = {"ust": [t for t in TURLER if TUR_ANA[t] == "ust"], "dis": [t for t in TURLER if TUR_ANA[t] == "ust"],
          "alt": [t for t in TURLER if TUR_ANA[t] == "alt"], "elbise": ["Elbise/Tulum"]}
TUR_METIN = {
    "Tişört/Atlet": ["a t-shirt", "a tank top", "a graphic tee"],
    "Gömlek/Bluz": ["a button-up shirt", "a blouse", "a polo shirt"],
    "Kazak/Hırka": ["a knit sweater", "a cardigan"],
    "Sweatshirt": ["a sweatshirt", "a hoodie", "a fleece pullover"],
    "Ceket/Mont": ["a jacket", "a coat", "a puffer jacket", "a blazer"],
    "Kot": ["denim jeans"],
    "Pantolon/Tayt": ["trousers", "pants", "sweatpants"],
    "Şort": ["shorts"],
    "Etek": ["a skirt"],
    "Elbise/Tulum": ["a dress", "a jumpsuit"],
}
RENKLER = {"black": "siyah", "white": "beyaz", "grey": "gri", "navy": "lacivert", "blue": "mavi", "red": "kırmızı",
           "green": "yeşil", "beige": "bej", "brown": "kahverengi", "orange": "turuncu", "pink": "pembe",
           "yellow": "sarı", "purple": "mor", "patterned": "desenli"}

_DF_KURAL = [("Elbise/Tulum", ["dress", "romper", "jumpsuit"]), ("Sweatshirt", ["sweatshirt", "hoodie"]),
             ("Kazak/Hırka", ["sweater", "cardigan"]), ("Tişört/Atlet", ["tee", "tank"]),
             ("Gömlek/Bluz", ["shirt", "polo", "blouse"]), ("Ceket/Mont", ["jacket", "coat", "vest"]),
             ("Şort", ["short"]), ("Etek", ["skirt"]), ("Kot", ["denim"]), ("Pantolon/Tayt", ["pant", "legging"])]

_AD_KURAL = [("Ceket/Mont", ["mont", "ceket", "blazer", "smokin"]), ("Sweatshirt", ["sweatshirt", "polar"]),
             ("Kazak/Hırka", ["kazak", "triko_ceket", "desenli_triko", "hirka"]),
             ("Gömlek/Bluz", ["gomlek", "polo"]), ("Tişört/Atlet", ["tisort", "formasi", "atlet"]),
             ("Kot", ["kot"]), ("Şort", ["sort"]), ("Etek", ["etek"]), ("Pantolon/Tayt", ["pantolon", "esofman"]),
             ("Elbise/Tulum", ["elbise", "tulum"])]


def df_turu(kategori2):
    c = (kategori2 or "").lower()
    for t, ks in _DF_KURAL:
        if any(k in c for k in ks):
            return t
    return None


def isimden_tur(ad):
    a = (ad or "").lower()
    for t, ks in _AD_KURAL:
        if any(k in a for k in ks):
            return t
    return None


def _maskeli_sec(skor, ana):
    s = np.asarray(skor, dtype=float).copy()
    if ana in IZINLI:
        izin = np.array([t in IZINLI[ana] for t in TURLER])
        s[~izin] = -np.inf
    return TURLER[int(np.argmax(s))]


class TurSiniflandirici:
    """Linear probe + hiyerarşi. Eğitim: FashionCLIP vb. vektörleri ve tür etiketleri."""

    def __init__(self, C=1.0):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
        self.siniflar = None

    def egit(self, X, y):
        self.lr.fit(X, y)
        self.siniflar = list(self.lr.classes_)
        return self

    def olasilik(self, X):
        p = self.lr.predict_proba(np.atleast_2d(X))
        out = np.zeros((p.shape[0], len(TURLER)))
        for j, c in enumerate(self.siniflar):
            out[:, TURLER.index(c)] = p[:, j]
        return out

    def tahmin(self, X, anakategoriler):
        return [_maskeli_sec(s, a) for s, a in zip(self.olasilik(X), anakategoriler)]

    def kaydet(self, yol):
        import joblib
        joblib.dump({"lr": self.lr, "siniflar": self.siniflar}, yol)

    @classmethod
    def yukle(cls, yol):
        import joblib
        d = joblib.load(yol)
        o = cls()
        o.lr, o.siniflar = d["lr"], d["siniflar"]
        return o


def tur_metin_vektorleri(embedder):
    out = []
    for t in TURLER:
        e = embedder.metin([f"a photo of {m}" for m in TUR_METIN[t]]).mean(0)
        out.append(e / np.linalg.norm(e))
    return np.stack(out)


def zero_shot_tur(X, metin_vek, anakategoriler=None):
    s = np.atleast_2d(X) @ metin_vek.T
    if anakategoriler is None:
        return [TURLER[i] for i in s.argmax(1)]
    return [_maskeli_sec(r, a) for r, a in zip(s, anakategoriler)]


def renk_metin_vektorleri(embedder):
    return embedder.metin([f"a photo of a {r} piece of clothing" for r in RENKLER])


def renk_tahmin(X, renk_vek):
    adlar = list(RENKLER.values())
    return [adlar[i] for i in (np.atleast_2d(X) @ renk_vek.T).argmax(1)]
