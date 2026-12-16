"""F-2: Az giyilen kıyafetler için kural tabanlı, açıklanabilir kombin önerisi.

Her öneri bir gerekçeyle gelir ("nötr renk", "aynı stil", "sık giydiğin parça"). Kara kutu model yerine
kural seçilmesinin sebebi skorla aynıdır: kullanıcı önerinin neden yapıldığını görebilmeli.

kombin_skoru = 0.45 × renk uyumu + 0.35 × stil uyumu + 0.20 × eşin kullanım sıklığı
  * renk uyumu : nötr renk (siyah, beyaz, gri, lacivert, bej, kahverengi) her şeyle 1.0; aynı renk 0.5
                 (tek renk kombin), desenli + desenli 0.4, diğer 0.7
  * stil uyumu : parmak izi modelinin metin karşılaştırmasıyla bulunan stil (günlük / resmi / spor) aynıysa 1.0, değilse 0.3
  * eş sıklığı : kullanıcının sık giydiği parçalarla eşleştirmek, önerinin gerçekten giyilme ihtimalini artırır
"""
import numpy as np

NOTR = {"siyah", "beyaz", "gri", "lacivert", "bej", "kahverengi"}
STIL_METIN = {"günlük": ["a casual everyday clothing item", "relaxed streetwear"],
              "resmi": ["a formal business clothing item", "an elegant suit piece"],
              "spor": ["a sporty athletic clothing item", "gym sportswear"]}
AGIRLIK = {"renk": 0.45, "stil": 0.35, "sıklık": 0.20}


def stil_vektorleri(embedder):
    out = []
    for s in STIL_METIN:
        e = embedder.metin(STIL_METIN[s]).mean(0)
        out.append(e / np.linalg.norm(e))
    return np.stack(out)


def stil_tahmin(V, stil_vek):
    adlar = list(STIL_METIN)
    return [adlar[i] for i in (np.atleast_2d(V) @ stil_vek.T).argmax(1)]


def renk_uyumu(r1, r2):
    if r1 in NOTR or r2 in NOTR:
        return 1.0
    if r1 == r2:
        return 0.5
    if r1 == "desenli" and r2 == "desenli":
        return 0.4
    return 0.7


def _tamamlayici(grup):
    return "alt" if grup in ("ust", "dis") else "ust"


def kombin_oner(gardirop, hedef_id, n=3, birlikte=None):
    """gardirop: [{'id','grup' ('ust'|'dis'|'alt'),'renk','stil','giyilme'}, ...]
    birlikte: {frozenset({id1,id2}), ...} daha önce birlikte giyilen çiftler (bilgi amaçlı).
    Döner: [{'es_id','skor','gerekce'}, ...] en iyiden kötüye."""
    birlikte = birlikte or set()
    hedef = next(x for x in gardirop if x["id"] == hedef_id)
    es_grup = _tamamlayici(hedef["grup"])
    adaylar = [x for x in gardirop if x["grup"] == es_grup and x["id"] != hedef_id]
    if not adaylar:
        return []
    maks = max(x["giyilme"] for x in adaylar) or 1
    out = []
    for a in adaylar:
        r = renk_uyumu(hedef.get("renk"), a.get("renk"))
        s = 1.0 if hedef.get("stil") == a.get("stil") else 0.3
        f = a["giyilme"] / maks
        skor = AGIRLIK["renk"] * r + AGIRLIK["stil"] * s + AGIRLIK["sıklık"] * f
        gerekce = []
        if r == 1.0:
            gerekce.append("nötr renk" if a.get("renk") in NOTR else "hedef parça nötr renkli")
        elif r == 0.5:
            gerekce.append("tek renk kombin")
        if s == 1.0:
            gerekce.append(f"aynı stil ({a.get('stil')})")
        if f >= 0.5:
            gerekce.append("sık giydiğin parça")
        if frozenset((hedef_id, a["id"])) in birlikte:
            gerekce.append("daha önce birlikte giydin")
        out.append({"es_id": a["id"], "skor": round(float(skor), 3), "gerekce": ", ".join(gerekce) or "renk uyumu"})
    return sorted(out, key=lambda x: -x["skor"])[:n]


def az_giyilenler(gardirop, en_fazla=1):
    """Giyilme sayısı `en_fazla` ve altındaki parçalar, en az giyilenden başlayarak."""
    return [x["id"] for x in sorted(gardirop, key=lambda x: (x["giyilme"], x.get("skor", 0))) if x["giyilme"] <= en_fazla]
