"""Benchmark metrikleri. Model gerektirmez; numpy + scikit-learn yeterli."""
import csv
from collections import Counter, defaultdict
from datetime import date

import numpy as np


def cevap_anahtari_yukle(yol):
    """dosya,tarih,dis_katman,ust,alt,emin_olunmayan  ->  {kök_ad: {...}}"""
    out = {}
    with open(yol, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            kok = r["dosya"].rsplit(".", 1)[0]
            y, a, g = map(int, r["tarih"].split("-"))
            out[kok] = {"tarih": date(y, a, g), "dis": r["dis_katman"].strip(), "ust": r["ust"].strip(),
                        "alt": r["alt"].strip(), "belirsiz": set((r.get("emin_olunmayan") or "").split())}
    return out


def gt_kimligi(kategori, satir, katman_ayrik):
    """Bir kesitin hangi gerçek kıyafete ait olduğu; belirsizse None.

    katman_ayrik: segmenter aynı fotoğrafta dış ve üst katmanı ayrı parça olarak verdi mi.
    """
    if kategori == "alt":
        return satir["alt"] or None
    if kategori == "dis":
        return satir["dis"] or None
    if kategori == "ust":
        if not satir["dis"]:
            return satir["ust"] or None
        return (satir["ust"] or None) if katman_ayrik else None
    return None


def kimlik_belirsiz_mi(kategori, satir):
    alan = {"alt": "alt", "dis": "dis_katman", "ust": "ust"}.get(kategori)
    return alan in satir["belirsiz"]


def seg_metrikleri(tahmin_kategorileri, gt):
    """tahmin_kategorileri: {kök: [kategori, ...]} (F-1 filtresinden sonra; aksesuarlar yok sayılır).

    Fotoğraf düzeyinde sayım: Üst grubu (dış + üst katman), Alt, Elbise (69 fotoğrafta hiç elbise yok).
    """
    TP = FP = FN = 0
    ust_var = ust_bulundu = alt_var = alt_bulundu = 0
    iki_katman = ayrildi = 0
    elbise_fp = 0
    for kok, satir in gt.items():
        k = Counter(tahmin_kategorileri.get(kok, []))
        pu, pa, pe = k["ust"] + k["dis"], k["alt"], k["elbise"]
        gu = int(bool(satir["dis"])) + int(bool(satir["ust"]))
        ga = int(bool(satir["alt"]))
        for p, g in ((pu, gu), (pa, ga), (pe, 0)):
            TP += min(p, g); FP += max(0, p - g); FN += max(0, g - p)
        elbise_fp += pe
        if gu:
            ust_var += 1; ust_bulundu += int(pu > 0)
        if ga:
            alt_var += 1; alt_bulundu += int(pa > 0)
        if gu == 2:
            iki_katman += 1; ayrildi += int(pu >= 2)
    return {"kesinlik": TP / max(TP + FP, 1), "duyarlilik": TP / max(TP + FN, 1),
            "ust_bulma": ust_bulundu / max(ust_var, 1), "alt_bulma": alt_bulundu / max(alt_var, 1),
            "katman_ayirma": ayrildi / max(iki_katman, 1), "fazla_parca": FP, "elbise_yanlis": elbise_fp,
            "TP": TP, "FP": FP, "FN": FN}


def eslestirme_metrikleri(gt_ids, tahmin_etiket, tarihler):
    """gt_ids: her kesitin gerçek kıyafet adı; tahmin_etiket: küme etiketi (kategori önekli, benzersiz);
    tarihler: kesitin fotoğraf tarihi. Giyilme sayısı = farklı gün sayısı."""
    from sklearn.metrics import adjusted_rand_score, completeness_score, homogeneity_score
    gt_ids, tahmin_etiket = list(gt_ids), list(tahmin_etiket)
    kume_gun = defaultdict(set)
    for e, t in zip(tahmin_etiket, tarihler):
        kume_gun[e].add(t)
    gercek_gun = defaultdict(set)
    kume_of = defaultdict(list)
    for g, e, t in zip(gt_ids, tahmin_etiket, tarihler):
        gercek_gun[g].add(t); kume_of[g].append(e)
    hatalar = []
    for g in gercek_gun:
        ana = Counter(kume_of[g]).most_common(1)[0][0]
        hatalar.append(abs(len(kume_gun[ana]) - len(gercek_gun[g])))
    hatalar = np.array(hatalar)
    return {"ARI": adjusted_rand_score(gt_ids, tahmin_etiket), "homojenlik": homogeneity_score(gt_ids, tahmin_etiket),
            "butunluk": completeness_score(gt_ids, tahmin_etiket), "MAE": float(hatalar.mean()),
            "tam_dogru": float((hatalar == 0).mean()), "kiyafet": len(gercek_gun),
            "bulunan_kume": len(set(tahmin_etiket)), "kesit": len(gt_ids)}


def recall_at_1(E, gt_ids, fotolar, kategoriler):
    """Her kesit için, başka bir fotoğraftaki aynı kategorideki en yakın kesit aynı kıyafet mi?
    Yalnızca başka fotoğrafta da görünen kıyafetler sayılır. Eşik gerektirmez."""
    E = np.asarray(E)
    S = E @ E.T
    isabet = toplam = 0
    for i in range(len(E)):
        aday = [j for j in range(len(E)) if fotolar[j] != fotolar[i] and kategoriler[j] == kategoriler[i]]
        if not any(gt_ids[j] == gt_ids[i] for j in aday):
            continue
        j = max(aday, key=lambda j: S[i, j])
        toplam += 1; isabet += int(gt_ids[j] == gt_ids[i])
    return isabet / max(toplam, 1), toplam


def esik_ayarla(E, kimlikler, kategoriler, negatif_kat=5, tohum=0, izgara=None):
    """Halka açık veride (DeepFashion) aynı/farklı kıyafet çiftlerini en iyi ayıran mesafe eşiği (F1)."""
    rng = np.random.default_rng(tohum)
    E = np.asarray(E)
    izgara = np.round(np.arange(0.02, 0.61, 0.01), 2) if izgara is None else izgara
    poz, neg = [], []
    by_kat = defaultdict(list)
    for i, k in enumerate(kategoriler):
        by_kat[k].append(i)
    for k, idx in by_kat.items():
        by_id = defaultdict(list)
        for i in idx:
            by_id[kimlikler[i]].append(i)
        for ids in by_id.values():
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    poz.append((ids[a], ids[b]))
        n_neg = negatif_kat * sum(len(v) * (len(v) - 1) // 2 for v in by_id.values())
        for _ in range(n_neg):
            a, b = rng.choice(idx, 2, replace=False)
            if kimlikler[a] != kimlikler[b]:
                neg.append((a, b))
    dp = np.array([1 - E[a] @ E[b] for a, b in poz])
    dn = np.array([1 - E[a] @ E[b] for a, b in neg])
    en_iyi = (0, None)
    for t in izgara:
        tp = (dp < t).sum(); fp = (dn < t).sum(); fn = (dp >= t).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > en_iyi[0]:
            en_iyi = (float(f1), float(t))
    return {"esik": en_iyi[1], "F1": en_iyi[0], "poz_cift": len(dp), "neg_cift": len(dn)}


def kesitleri_esle(parca_kategorileri, satir):
    """Bir fotoğraftaki parçaları (kategori listesi) gerçek kıyafetlere bağlar; uçtan uca değerlendirme için.

    Üst grubunda gerçekte iki katman (dış + üst) varken sistem tek parça verirse, parça dış katmana
    (görüntünün çoğunu kaplayan) bağlanır ve iç katman "bulunamadı" sayılır. Bu, katman ayıramayan
    sistemin gerçek dünyadaki bedelidir.
    Döner: her parça için (kimlik ya da None, karışık_mı)."""
    ust_gt = [x for x in (satir["dis"], satir["ust"]) if x]
    ust_idx = [i for i, k in enumerate(parca_kategorileri) if k in ("dis", "ust")]
    out = [(None, False)] * len(parca_kategorileri)
    for i, k in enumerate(parca_kategorileri):
        if k == "alt":
            out[i] = (satir["alt"] or None, False)
    if len(ust_gt) == 1:
        for i in ust_idx:
            out[i] = (ust_gt[0], False)
    elif len(ust_gt) == 2:
        kats = {parca_kategorileri[i] for i in ust_idx}
        if {"dis", "ust"} <= kats:
            for i in ust_idx:
                out[i] = (satir["dis"] if parca_kategorileri[i] == "dis" else satir["ust"], False)
        else:
            for i in ust_idx:
                out[i] = (satir["dis"], True)
    return out


def uctan_uca(kesitler, etiketler, gt):
    """Kıyafet düzeyinde giyilme sayısı doğruluğu; BÜTÜN gerçek kıyafetler üzerinden.

    kesitler: [{'kimlik': ad ya da None, 'tarih': date}, ...]; etiketler: sistemin küme etiketi.
    Hiç bulunamayan kıyafetin tahmini giyilme sayısı 0'dır."""
    gercek = defaultdict(set)
    for r in gt.values():
        for k in ("dis", "ust", "alt"):
            if r[k]:
                gercek[r[k]].add(r["tarih"])
    kume_gun = defaultdict(set)
    for x, e in zip(kesitler, etiketler):
        kume_gun[e].add(x["tarih"])
    kume_of = defaultdict(list)
    for x, e in zip(kesitler, etiketler):
        if x["kimlik"]:
            kume_of[x["kimlik"]].append(e)
    hata, bulunan, tahmin = [], 0, {}
    for g, gunler in gercek.items():
        if kume_of[g]:
            bulunan += 1
            p = len(kume_gun[Counter(kume_of[g]).most_common(1)[0][0]])
        else:
            p = 0
        tahmin[g] = p
        hata.append(abs(p - len(gunler)))
    hata = np.array(hata)
    return {"kiyafet": len(gercek), "bulunan_orani": bulunan / len(gercek), "MAE": float(hata.mean()),
            "tam_dogru": float((hata == 0).mean()), "bir_hata_icinde": float((hata <= 1).mean()),
            "tahmini_kiyafet_sayisi": len(set(etiketler)), "tahmin": tahmin,
            "gercek": {g: len(v) for g, v in gercek.items()}}


def kullanici_simule_esik(E, kimlikler, kategoriler, yontem, izgara, n_kullanici=20, kiyafet=40, tohum=0):
    """Eşleştirme yönteminin eşiğini halka açık veride seç: rastgele 'kullanıcılar' oluştur (her biri `kiyafet`
    adet kıyafet), kesitleri rastgele sırayla ver, ortalama ARI'yi en yükselten eşiği döndür.
    yontem(E_alt, kategoriler_alt, esik) -> etiketler."""
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(tohum)
    E = np.asarray(E)
    tum = sorted(set(kimlikler))
    by_id = defaultdict(list)
    for i, k in enumerate(kimlikler):
        by_id[k].append(i)
    kullanicilar = []
    for _ in range(n_kullanici):
        sec = rng.choice(len(tum), min(kiyafet, len(tum)), replace=False)
        ix = [i for j in sec for i in by_id[tum[j]]]
        rng.shuffle(ix)
        kullanicilar.append(ix)
    skor = []
    for t in izgara:
        a = [adjusted_rand_score([kimlikler[i] for i in ix], yontem(E[ix], [kategoriler[i] for i in ix], t))
             for ix in kullanicilar]
        skor.append(float(np.mean(a)))
    j = int(np.argmax(skor))
    return {"esik": float(izgara[j]), "ARI_deepfashion": skor[j], "egri": list(zip(map(float, izgara), skor))}
