"""Sürdürülebilirlik skoru (F-3): EM ekibinin AHP ağırlıkları ve kumaş etki puanları.

Skor = 100 × (0,45 × kullanım + 0,12 × maliyet verimliliği + 0,43 × (1 − kumaş etki puanı K))
Kaynak: final raporu, Tablo 26 (ağırlıklar) ve Tablo 34 (kumaş etki puanları).
"""
from datetime import date

KUMAS_ETKI = {
    "geri dönüştürülmüş pamuk": 0.04, "kenevir": 0.13, "keten": 0.25, "lyocell": 0.32, "viskon": 0.32,
    "geri dönüştürülmüş polyester": 0.35, "polyester": 0.44, "naylon": 0.44, "akrilik": 0.44,
    "karışım": 0.52, "yün": 0.53, "pamuk": 0.58, "organik pamuk": 0.60, "deri": 0.69,
}
VARSAYILAN_KUMAS = "karışım"


def donem_gun(tarihler, en_az=30):
    t = [x for x in tarihler if x]
    if not t:
        return en_az
    return max(en_az, (max(t) - min(t)).days + 1)


def parca_skoru(giyilme, fiyat, kumas, donem, ayar=None):
    """Tek kıyafetin skoru ve bileşenleri (0–100)."""
    wk, wm, wz = (0.45, 0.12, 0.43) if ayar is None else (ayar.agirlik_kullanim, ayar.agirlik_maliyet,
                                                           ayar.agirlik_malzeme)
    hedef_ay = 2.0 if ayar is None else ayar.hedef_aylik_giyim
    ref = 200.0 if ayar is None else ayar.giyim_basi_maliyet_ref
    hedef = max(1.0, donem / 30.0 * hedef_ay)
    kullanim = min(giyilme / hedef, 1.0)
    gbm = fiyat / max(giyilme, 1)
    maliyet = 1.0 / (1.0 + gbm / ref)
    K = KUMAS_ETKI.get((kumas or VARSAYILAN_KUMAS).strip().lower(), KUMAS_ETKI[VARSAYILAN_KUMAS])
    malzeme = 1.0 - K
    toplam = 100 * (wk * kullanim + wm * maliyet + wz * malzeme)
    return {"skor": round(toplam), "kullanim": round(100 * kullanim), "maliyet": round(100 * maliyet),
            "malzeme": round(100 * malzeme), "giyim_basi_maliyet": round(gbm), "kumas_etki": K}


def gardirop_skoru(skorlar):
    s = [x["skor"] for x in skorlar]
    return round(sum(s) / len(s)) if s else None


VARSAYILAN_FIYAT = {"Tişört/Atlet": 400, "Gömlek/Bluz": 800, "Kazak/Hırka": 1000, "Sweatshirt": 900,
                    "Ceket/Mont": 2500, "Kot": 1200, "Pantolon/Tayt": 900, "Şort": 500, "Etek": 700,
                    "Elbise/Tulum": 1200}
VARSAYILAN_KUMAS_TUR = {"Tişört/Atlet": "pamuk", "Gömlek/Bluz": "pamuk", "Kazak/Hırka": "akrilik",
                        "Sweatshirt": "karışım", "Ceket/Mont": "polyester", "Kot": "pamuk",
                        "Pantolon/Tayt": "karışım", "Şort": "pamuk", "Etek": "polyester", "Elbise/Tulum": "viskon"}
