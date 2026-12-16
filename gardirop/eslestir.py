"""Aynı kıyafeti farklı fotoğraflarda eşleştirme.

İki kullanım:
  * toplu_kumele : prototipteki yöntem; bir kişinin bütün parçalarını bir kerede gruplar.
  * eslestir / ArtimliEslestirici : üretimdeki yöntem; fotoğraflar tek tek gelir, her yeni parça
    kullanıcının mevcut kıyafetleriyle karşılaştırılır. Backend'de pgvector'ın `<=>` (kosinüs mesafesi)
    sorgusu ile birebir aynı mantık.
Mesafe = 1 - kosinüs benzerliği (vektörler L2-normalize).
"""
import numpy as np


def kosinus_mesafe(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return 1.0 - a @ b.T


def eslestir(yeni_vektor, adaylar, esik):
    """adaylar: [(kiyafet_id, vektor), ...] (aynı kategori, aynı kullanıcı).

    Döner: (kiyafet_id ya da None, en küçük mesafe). None => yeni kıyafet.
    Bir kıyafetin birden çok görünüm vektörü varsa her biri ayrı aday olarak verilebilir (en_yakin_uye modu).
    """
    if not adaylar:
        return None, None
    ids = [a[0] for a in adaylar]
    M = np.stack([np.asarray(a[1], dtype=np.float32) for a in adaylar])
    d = kosinus_mesafe(np.asarray(yeni_vektor, dtype=np.float32), M)[0]
    i = int(np.argmin(d))
    return (ids[i] if d[i] < esik else None), float(d[i])


def eslestir_ortalama(yeni_vektor, adaylar, esik):
    """Ortalama mesafe modu: aday kıyafetin BÜTÜN görünümlerine olan ortalama mesafe kullanılır.

    Toplu kümelemede kazanan "average linkage" kuralının artımlı karşılığı; tek bir benzer görünüm
    yüzünden zincirleme birleşmeyi (A~B, B~C => A=C) önler.
    adaylar: [(kiyafet_id, vektor), ...] — aynı kiyafet_id birden çok kez geçebilir.
    Backend karşılığı:
      SELECT kiyafet_id, AVG(vektor <=> :v) AS mesafe FROM gorunum
      WHERE kullanici_id=:u AND grup=:g GROUP BY kiyafet_id ORDER BY mesafe LIMIT 1;
    """
    if not adaylar:
        return None, None
    ids = [a[0] for a in adaylar]
    M = np.stack([np.asarray(a[1], dtype=np.float32) for a in adaylar])
    d = kosinus_mesafe(np.asarray(yeni_vektor, dtype=np.float32), M)[0]
    toplam, sayi = {}, {}
    for k, x in zip(ids, d):
        toplam[k] = toplam.get(k, 0.0) + float(x)
        sayi[k] = sayi.get(k, 0) + 1
    ort = {k: toplam[k] / sayi[k] for k in toplam}
    k = min(ort, key=ort.get)
    return (k if ort[k] < esik else None), ort[k]


class ArtimliEslestirici:
    """Bellekte çalışan artımlı eşleştirici (demo ve benchmark için; backend'de karşılığı veritabanıdır).

    mod="ortalama"    : kıyafetin bütün görünümlerine ortalama mesafe (önerilen; average linkage karşılığı).
    mod="en_yakin_uye": kıyafetin en yakın görünümüne mesafe (single linkage karşılığı; zincirleme riskli).
    mod="merkez"      : her kıyafet tek vektörle (görünümlerin normalize ortalaması) temsil edilir.
    """

    def __init__(self, esik, mod="ortalama"):
        self.esik, self.mod = esik, mod
        self.uyeler = {}
        self._sayac = 0

    def _adaylar(self, kat):
        grup = self.uyeler.get(kat, {})
        if self.mod == "merkez":
            out = []
            for k, vs in grup.items():
                m = np.mean(vs, axis=0)
                out.append((k, m / np.linalg.norm(m)))
            return out
        return [(k, v) for k, vs in grup.items() for v in vs]

    def ekle(self, kategori, vektor):
        fn = eslestir_ortalama if self.mod == "ortalama" else eslestir
        kid, d = fn(vektor, self._adaylar(kategori), self.esik)
        if kid is None:
            self._sayac += 1
            kid = f"k{self._sayac}"
            self.uyeler.setdefault(kategori, {})[kid] = []
        self.uyeler[kategori][kid].append(np.asarray(vektor, dtype=np.float32))
        return kid, d


def toplu_kumele(E, esik, yontem="average"):
    """Tek kategori içindeki vektörleri gruplar. yontem: average | complete | single | dbscan."""
    E = np.asarray(E)
    if len(E) == 0:
        return np.array([], dtype=int)
    if len(E) == 1:
        return np.array([0])
    if yontem == "dbscan":
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=esik, min_samples=1, metric="cosine").fit_predict(E)
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage=yontem,
                                   distance_threshold=esik).fit_predict(E)
