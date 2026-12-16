"""Dijital Gardırop — ortak çekirdek modül.

Aynı kod üç yerde kullanılır:
  * benchmark ve deney notebook'ları (Colab),
  * Gradio demo,
  * backend GPU/CPU worker'ı (FastAPI + Redis + Postgres/pgvector).

Model gerektirmeyen parçalar (tarih okuma, eşleştirme, skor, metrikler) torch olmadan da içe aktarılabilir.
"""
from .ayarlar import Ayarlar, KATEGORILER, KATEGORI_ADI
from .eslestir import eslestir, eslestir_ortalama, ArtimliEslestirici, toplu_kumele
from .skor import parca_skoru, gardirop_skoru, KUMAS_ETKI
from .veri import tarih_oku, foto_yukle

__all__ = ["Ayarlar", "KATEGORILER", "KATEGORI_ADI", "eslestir", "eslestir_ortalama", "ArtimliEslestirici", "toplu_kumele",
           "parca_skoru", "gardirop_skoru", "KUMAS_ETKI", "tarih_oku", "foto_yukle"]
__version__ = "2.0.0"
