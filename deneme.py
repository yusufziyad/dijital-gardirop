"""Modellerin duman testi: dört örnek fotoğrafı veritabanı olmadan işler.

Çalıştırma: python deneme.py (ilk seferde yaklaşık 1 GB model iner)
Turuncu sweatshirt 23-03-2022 ve 09-05-2022 fotoğraflarında aynı kıyafet olarak eşleşmelidir.
"""
import glob
import os

from gardirop import ArtimliEslestirici, Ayarlar
from gardirop.pipeline import Pipeline

ayar = Ayarlar.yukle("ayarlar.json")
P = Pipeline(ayar)
print(f"modeller: {ayar.segmenter} + {ayar.embedder} | vektör boyutu: {P.vektor_boyutu} | "
      f"eşleştirme: {ayar.eslestirme_modu}, eşik {ayar.esik}\n")

hafiza = ArtimliEslestirici(ayar.esik, ayar.eslestirme_modu)
for yol in sorted(glob.glob("ornek_fotolar/*.jpg"), key=lambda p: os.path.basename(p)[6:10] + os.path.basename(p)[3:5]):
    r = P.foto_isle(yol, dosya_adi=os.path.basename(yol))
    print(f"{os.path.basename(yol)}  tarih={r['tarih']}  süre(ms)={r['sure_ms']}")
    for p in r["parcalar"]:
        grup = "alt" if p["kategori"] == "alt" else "ust"
        kid, d = hafiza.ekle(grup, p["vektor"])
        durum = "YENİ kıyafet" if d is None or d >= ayar.esik else f"mevcut kıyafet (ortalama mesafe {d:.3f})"
        print(f"   {p['kategori_adi']:10s} {p['tur'] or '-':14s} {p['renk'] or '-':10s} -> {kid}: {durum}")
    print()
