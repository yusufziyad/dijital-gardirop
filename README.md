# Dijital Gardırop

Galeri fotoğraflarından giysileri bulan, aynı giysiyi farklı günlerde eşleştirerek giyilme sayısını çıkaran ve her giysi için 0–100 arası sürdürülebilirlik skoru hesaplayan prototip.

Galatasaray Üniversitesi, IND496 / INF493, Grup 5: Muhammet Buğrahan Güçlü, Ahmet Hakan Yıldız, Barış Özdede, Yusuf Ziya Demirbaş.

## Çalıştırma

Gereken tek program [Docker Desktop](https://www.docker.com/products/docker-desktop/). Docker açıkken proje klasöründe:

```bash
docker compose up --build
```

İlk açılışta paketler ve yaklaşık 1 GB model indirilir. Docker için en az 4 GB bellek ve 10 GB boş disk ayrılmalıdır. Terminalde `hazır` yazısı görününce:

- Arayüz: http://localhost:7860
- API dokümantasyonu: http://localhost:8000/docs

Arayüzde **Örnek fotoğrafları yükle** düğmesine basın. Dört fotoğraf işlendikten sonra **Gardırobum** ve **Kombin önerisi** sekmeleri dolar. Docker kurulumu CPU kullanır; fotoğraf başına süre birkaç saniyedir.

Kapatmak için `Ctrl+C`. Kayıtlı verileri de silmek için `docker compose down -v`.

## Mimari

```
Arayüz (Gradio) → API (FastAPI) → Redis kuyruğu → Worker (modeller) → PostgreSQL + pgvector
                        ↑___________ Redis önbelleği / gardırop sorgusu ___________|
```

1. API fotoğrafı kaydeder, kuyruğa iş yazar ve hemen cevap verir.
2. Worker fotoğrafı SegFormer ile parçalara ayırır, her parça için Marqo-FashionSigLIP vektörü çıkarır.
3. Parça, kullanıcının aynı gruptaki kıyafetleriyle karşılaştırılır. Ortalama kosinüs mesafesi 0,13'ün altındaysa o kıyafete eklenir, değilse yeni kıyafet açılır.
4. Fotoğraf silinir; yalnızca kıyafet kesiti, vektör ve tarih kalır.
5. API giyilme sayısını, skoru ve kombin önerilerini bu kayıtlardan hesaplar.

Worker kapanırsa elindeki iş kuyruğa geri döner. İkinci worker için: `docker compose up --scale worker=2`.

## Klasörler

| Yol | İçerik |
| --- | --- |
| `gardirop/` | Model katmanı: segmentasyon, vektör, etiketleme, eşleştirme, skor, kombin |
| `backend/` | API, worker ve veritabanı şeması |
| `arayuz/` | API'ye bağlı Gradio arayüzü |
| `ayarlar.json` | Final model, eşik ve skor ayarları |
| `notebooks/` | Rapordaki ölçümlerin Colab not defterleri |
| `sonuclar/` | Ölçümlerin ham çıktıları |
| `testler/` | Model gerektirmeyen testler |
| `deneme.py` | Modellerin veritabanı olmadan denenmesi |

## API

| İstek | İşlev |
| --- | --- |
| `POST /photos` | Fotoğraf yükler; tarih verilmezse EXIF'ten ya da dosya adından okunur |
| `GET /photos/{id}` | İşlem durumu |
| `GET /users/{id}/wardrobe` | Kıyafetler, giyilme sayıları ve skorlar |
| `GET /users/{id}/least-worn` | Az giyilen kıyafetler |
| `GET /users/{id}/outfits/{kiyafet_id}` | Kombin önerileri ve gerekçeleri |
| `PATCH /items/{id}` | Fiyat ve kumaş düzeltme |
| `GET /items/{id}/image` | Kıyafet görseli |
| `GET /health` | Hazır worker ve kuyruk uzunluğu |

Prototipte kullanıcı girişi yoktur; servisler yalnızca kendi bilgisayarınızdan erişilebilir.

## Testler ve sonuçlar

Python 3.12 ile:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt scipy==1.18.1 scikit-learn==1.9.1
python testler/test_yerel.py
python testler/test_sonuclar.py
```

`test_sonuclar.py`, rapordaki giyilme hatalarını (Tablo 42 ve 45) ve ARI değerlerini (Tablo 45) kayıtlı vektörlerden yeniden hesaplar.

| Ölçüm (69 gerçek fotoğraf, 60 giysi) | Sonuç |
| --- | --- |
| Parça kesinliği | %97,5 |
| Giyilme hatası, giysi başına | 1,22 |
| Tür doğruluğu | %72,3 |
| Fotoğraf başına model süresi, T4 GPU | 112 ms |

Test setindeki 69 fotoğraf kişisel veri olduğu için depoda yoktur; `01_benchmark` ve `02_final` bu fotoğraflar olmadan baştan çalıştırılamaz. Vektörler, etiketler ve çıktılar `sonuclar/` ve `veri/` klasörlerindedir. `03_backend`, yük testinin yapıldığı Colab oturumunun kaydıdır; oradaki kod backend'in ölçüm anındaki sürümüdür.

## Model lisansları

SegFormer ağırlıkları yalnızca ticari olmayan kullanıma açıktır. Marqo-FashionSigLIP Apache 2.0 lisanslıdır.
