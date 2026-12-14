# Türkçe Duygu Analizi

**Türkçe ürün yorumlarını olumlu, nötr veya olumsuz olarak sınıflandır.** Tek bir yorumu analiz et, bir CSV dosyasındaki yorumları topluca işle veya aynı yorum için TF-IDF + LR, Linear SVM ve ELECTRA-small tahminlerini karşılaştır.

[![CI](https://github.com/aardaagul/turkish-sentiment/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aardaagul/turkish-sentiment/actions/workflows/ci.yml)
[![Canlı Demo](https://img.shields.io/badge/Canl%C4%B1%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://aardaagul-turkish-sentiment.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

**[Canlı demo](https://aardaagul-turkish-sentiment.streamlit.app/)** · [Kurulum](#kurulum) · [Deney sonuçları](#deney-sonuçları) · [Model ağırlıkları](https://github.com/aardaagul/turkish-sentiment/releases/tag/v1.0.0) · [Model kartı](MODEL_CARD.md)

![Streamlit demosunda tekil analiz ve aynı yorum için model karşılaştırması](docs/demo.gif)

[Masaüstü](docs/demo.png) · [Model karşılaştırması](docs/karsilastirma.png) · [Mobil](docs/mobil.png)

## Veri seti

SentiTurca’nın e-ticaret bölümündeki **103.920** Trendyol ve Hepsiburada yorumunu kullandım. Yorumlara eşlik eden kullanıcı puanlarını 1–2 yıldız olumsuz, 3 yıldız nötr ve 4–5 yıldız olumlu olarak eşledim. Kaynak veri **CC BY-SA 4.0** lisanslıdır. [Veri kartı](https://huggingface.co/datasets/turkish-nlp-suite/SentiTurca) · [Altinok, 2025](https://arxiv.org/abs/2512.22100)

Kaynak dosyalar doğrulanarak `data/raw/` altında saklanır. Temizlenen kayıtların arasından sabit tohumla 16.000 yorum seçildi. Sınıf oranları korunarak 12.800 eğitim, 1.600 doğrulama ve 1.600 test kaydı oluşturuldu. [Veri dağılımı ve 20 yorum incelemesi](reports/eda_inceleme.md)

## Deney sonuçları

API varsayılan modeli doğrulama makro-F1 ile seçer. Bu deneyde seçilen model **ELECTRA-small**. Aşağıdaki tüm test skorları aynı 1.600 yorumda üretildi.

| Model | Doğrulama makro-F1 | Test makro-F1 | Test doğruluk | Eğitim (sn) | Tekli CPU (ms) | Toplu CPU (ms/yorum) | Boyut (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 0,6946 | 0,6979 | 0,7825 | 29,3 | 1,05 | 0,12 | 2,48 |
| TF-IDF + Linear SVM | 0,6935 | 0,7068 | 0,7894 | 29,8 | 0,65 | 0,11 | 3,22 |
| ELECTRA-small | 0,7217 | 0,7583 | 0,8237 | 102,3 | 9,16 | 4,42 | 55,99 |

Klasik eğitim süreleri Intel Core i7-13620H üzerinde hiperparametre araması ve son uyarlamayı kapsıyor. Transformer ince ayarı **NVIDIA GeForce RTX 4060 Laptop GPU** üzerinde çalıştı. CPU çıkarımı aynı bilgisayarda dört iş parçacığıyla, 64 yorumda ve üç tekrarın medyanıyla ölçüldü. Tekli ve toplu ölçümler tokenizer veya TF-IDF dâhil tahmin süresini içeriyor. [Tam deney kaydı](reports/metrics.json)

| Karşılaştırılan klasik model | ELECTRA makro-F1 farkı (puan) | %95 güven aralığı |
| --- | ---: | ---: |
| TF-IDF + LR | 6,04 | 3,45 ile 8,72 |
| TF-IDF + Linear SVM | 5,16 | 2,56 ile 7,88 |

ELECTRA-small’ın iki klasik modele karşı makro-F1 kazanımı, eşleştirilmiş bootstrap güven aralıklarında da görüldü. Aralıklar aynı test yorumlarının 2.000 tabakalı, eşleştirilmiş bootstrap tekrarından hesaplandı.

![Üç modelin aynı test setindeki karışıklık matrisleri](reports/figures/confusion.png)

[36 yanlış tahminin incelemesi ve olumsuzluk örnekleri](reports/hata_analizi.md)

## Canlı demo

Kurulum yapmadan tarayıcıda denemek için **[aardaagul-turkish-sentiment.streamlit.app](https://aardaagul-turkish-sentiment.streamlit.app/)** adresini aç. Streamlit Community Cloud dağıtımı (`deploy/streamlit_cloud.py`, Python 3.12), `v1.0.0` sürümündeki SHA-256 doğrulamalı ağırlıkları indirerek üç modeli (ONNX Runtime üzerinde **ELECTRA-small**, **TF-IDF + LR**, **TF-IDF + Linear SVM**) ve CSV toplu analiz akışını tek oturumda çalıştırır. İlk açılışta veya ilk analizde model ağırlıkları indirilirken birkaç saniye bekletebilir.

## Kurulum

Python 3.12 ile proje klasöründe çalıştır. Windows’ta etkinleştirme komutu `.\.venv\Scripts\Activate.ps1`, macOS ve Linux’ta `source .venv/bin/activate`.

```bash
git clone https://github.com/aardaagul/turkish-sentiment.git
cd turkish-sentiment
python -m venv .venv
```

Sanal ortamı etkinleştir, modeli indir ve API’yi başlat.

```bash
python -m pip install -r requirements.txt -r requirements-transformer.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m src.fetch_models
python -m uvicorn app.api:app --port 8000
```

İkinci terminalde aynı ortamı etkinleştirip demoyu başlat.

```bash
python -m streamlit run app/demo.py
```

Tarayıcıda [demo](http://localhost:8501) ve [API dokümantasyonu](http://127.0.0.1:8000/docs) açılır. İndirme komutu sürüm arşivlerinin SHA-256 özetlerini kontrol eder. Yalnızca klasik modellerle çalışmak için `requirements.txt` yeterlidir. Model indirirken `--baseline-only` ver. Bu seçimde tekil ve CSV analizi kullanılabilir.

### Docker Compose

```bash
python -m src.fetch_models
docker compose up --build
```

API’yi tek başına çalıştırmak için:

```bash
docker build -t turkish-sentiment .
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/models:/app/models:ro" turkish-sentiment
```

PowerShell’de model dizini bağı için `-v "${PWD}/models:/app/models:ro"` kullan. Docker API imajı CPU PyTorch ile çalışır. Model ağırlıkları `models/` dizininden salt okunur bağlanır.

## API

| Yöntem | Adres | İşlev |
| --- | --- | --- |
| GET | `/health` | Servis durumunu döndürür. |
| GET | `/model-info` | Kullanılabilir modelleri, model seçimini ve girdi sınırlarını listeler. |
| POST | `/predict` | Tek metin için `label`, `confidence`, `scores` ve `model_version` döndürür. |
| POST | `/predict/batch` | En fazla 64 metin için giriş sırasıyla `results` döndürür. |

```json
{"text": "Ürün beklediğimden daha kaliteli çıktı."}
```

Toplu istek gövdesi `{"texts":["Çok beğendim.","Kutu ezilmiş geldi."]}` biçimindedir. Her iki tahmin isteğinde isteğe bağlı `model` alanı `lr`, `svm`, `electra` veya `berturk` alır. Varsayılan seçim doğrulama makro-F1 puanına dayanır. Boş metin, 1.000 karakteri aşan yorum veya 64’ü aşan grup `422` döndürür. API ağırlıkları başlangıçta bir kez yükler.

## Deneyi yeniden çalıştır

Yerel CUDA kurulumu için Python 3.12 ve NVIDIA sürücüsü gerekir. Colab’da [Transformer defterini aç](https://colab.research.google.com/github/aardaagul/turkish-sentiment/blob/main/notebooks/03_transformer.ipynb) ve GPU çalışma zamanı seç.

```bash
python -m pip install -r requirements-dev.txt -r requirements-transformer.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m src.data
python -m src.eda
python -m src.train_baseline
python -m src.train_transformer
python -m src.evaluate
```

ELECTRA-small CPU’da da eğitilebilir. CPU indeksinden PyTorch kur ve `python -m src.train_transformer --cpu` çalıştır. BERTurk deneyi için `python -m src.train_transformer --model berturk` ve ardından `python -m src.evaluate --models lr svm berturk` kullan.

Kaynak revizyonu, örneklem boyutu, seed ve eğitim ayarları [config.yaml](configs/config.yaml) dosyasında sabitlenir. Değerlendirme, parmak izleri eşleşmeyen ağırlık veya veri bölmesi kullanıldığında durur.

- **TF-IDF** · Türkçe harf dönüşümü ile kelime 1–2 ve karakter 3–5 n-gram denenir. Uzayan harfler kısaltılır. Olumsuzluk kelimeleri, Türkçe karakterler ve duygu taşıyan noktalama korunur. `C` doğrulama puanıyla seçilir. SVM puanları eğitim katlamalarıyla kalibre edilir.
- **ELECTRA-small** · Harf büyüklüğü, emoji ve noktalama korunur. HTML, bağlantı, bilinen iletişim biçimleri ve sayısal puan ifadesi temizlenir. Dinamik dolgulama, en çok 128 token, 5e-5 öğrenme oranı, 16 eğitim örneği/batch ve 3 epoch kullanılır. En iyi checkpoint doğrulama makro-F1 ile seçilir.
- **Bölmeler** · Çelişen etiketli kopyalar çıkarılır. Kalan tekrarlar örneklemeden ve bölmeden önce elenir. TF-IDF yalnızca eğitim verisine fit edilir. Kullanıcı ve ürün kimliği kaynak kayıtlarda bulunmadığından bu düzeyde gruplama yapılamaz.

| Klasör | İçerik |
| --- | --- |
| [notebooks](notebooks/) | EDA, klasik modeller ve Colab BERTurk akışı |
| [src](src/) | Veri, eğitim, değerlendirme ve çıkarım |
| [app](app/) | FastAPI ve Streamlit |
| [deploy](deploy/) | Streamlit Community Cloud giriş noktası ve ONNX dışa aktarım |
| [reports](reports/) | Deney parmak izleri, grafikler ve incelemeler |
| [tests](tests/) | Ön işleme, bölme, API ve CSV testleri |

## Testler

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest -q
```

GitHub Actions lint, test ve Docker imaj kontrollerini çalıştırır. Model eğitimi ve deney ağırlıklarının indirilmesi CI dışında yürütülür.

## Sınırlamalar

Model ürün yorumlarında değerlendirilmiştir. Sosyal medya, film yorumları, bölgesel dil ve ironi için aynı başarı beklenmemelidir. Üç yıldız çok farklı yorumları bir araya getirebilir. API metni uygulama günlüğüne veya bir veritabanına yazmaz. Demo girdiyi tarayıcı oturumu boyunca tutar; yerel kurulumda analiz için yapılandırılan API’ye gönderir, canlı Community Cloud sürümünde ise çıkarımı doğrudan oturum içinde çalıştırır. Model puanlarını işe alım, kredi veya hukuki değerlendirmede tek başına kullanma. Sonraki deneyde nötr örnekler insan eliyle yeniden etiketlenebilir ve başka bir metin türü bağımsız kümede ölçülebilir. [Model kartı](MODEL_CARD.md)

**Geliştirici** · [Muhammed Arda Gül](https://github.com/aardaagul)

**Lisans** · Kod MIT. Veri ve model paketlerinin koşulları ayrı belgelenir. [Kod lisansı](LICENSE) · [Model ve veri kaynakları](MODEL_LICENSE.md)
