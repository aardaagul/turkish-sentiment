# Model kartı · Türkçe Duygu Analizi

**Sürüm** · v1.0.0

**Tarih** · 10 Aralık 2026

**Varsayılan model** · ELECTRA-small (electra-v1)

## Amaç ve kullanım

Bu proje Türkçe ürün yorumlarını `NEGATIVE`, `NEUTRAL` ve `POSITIVE` olarak sınıflandırır. Tekli analiz, CSV yorum taraması ve model karşılaştırması için kullanılabilir. Ürün analizinde tahminler insan incelemesini destekler.

## Eğitim verisi

SentiTurca e-ticaret verisinin 103.920 ham yorumu incelendi. Filtreleme, tekrar ve çelişen etiket elemesinden sonra 101.200 kullanılabilir yorum kaldı. Deney, tabakalı seçilen 16.000 örneği 12.800 eğitim, 1.600 doğrulama ve 1.600 test kaydına ayırır. Kaynakta kullanıcı yıldızları 1–2 olumsuz, 3 nötr, 4–5 olumlu kabul edildi. Veri CC BY-SA 4.0, ELECTRA başlangıç modeli MIT lisanslıdır. [Veri kartı](https://huggingface.co/datasets/turkish-nlp-suite/SentiTurca) · [ELECTRA model kartı](https://huggingface.co/dbmdz/electra-small-turkish-cased-discriminator) · [Kaynak ve paket lisansları](MODEL_LICENSE.md)

## Değerlendirme

ELECTRA-small üç etiket için ince ayarlandı. Lojistik regresyon ve Linear SVM için kelime ve karakter TF-IDF denendi. Tüm model seçimleri doğrulama makro-F1 üzerinden yapıldı. Test kümesi final değerlendirmesinde açıldı.

| Model | Doğrulama makro-F1 | Test makro-F1 | Test doğruluk | Eğitim (sn) | Tekli CPU (ms) | Toplu CPU (ms/yorum) | Boyut (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 0,6946 | 0,6979 | 0,7825 | 29,3 | 1,05 | 0,12 | 2,48 |
| TF-IDF + Linear SVM | 0,6935 | 0,7068 | 0,7894 | 29,8 | 0,65 | 0,11 | 3,22 |
| ELECTRA-small | 0,7217 | 0,7583 | 0,8237 | 102,3 | 9,16 | 4,42 | 55,99 |

Varsayılan modelin sınıf bazlı test sonuçları

| Sınıf | Precision | Recall | F1 | Destek |
| --- | ---: | ---: | ---: | ---: |
| Olumsuz | 0,821 | 0,808 | 0,815 | 381 |
| Nötr | 0,591 | 0,530 | 0,559 | 281 |
| Olumlu | 0,885 | 0,918 | 0,901 | 938 |

ELECTRA-small’ın iki klasik modele karşı makro-F1 kazanımı, eşleştirilmiş bootstrap güven aralıklarında da görüldü. [Matrisler](reports/figures/confusion.png) · [Hata incelemesi](reports/hata_analizi.md) · [Deney verisi](reports/metrics.json)

## Sınırlamalar ve olası önyargılar

- E-ticaret metinleri ve olumlu sınıf veri setinde ağırlıklı. Model film yorumları, sosyal medya, bölgesel dil veya farklı ürün alanları için ayrıca ölçülmelidir.
- Üç yıldız, karışık ve belirsiz ifadeleri tek etikette toplar. Argo, alay, yazım farklılıkları, olumsuzluk ve yoruma konu olan birden fazla ürün özelliği hataya yol açabilir.
- Dönen puanlar model çıktılarıdır. Modelin gerçek dünyadaki hata olasılığı olarak yorumlanmamalıdır. SVM için eğitim içi sigmoid kalibrasyon uygulandı. ELECTRA için harici olasılık kalibrasyonu ölçülmedi.
- Temizlik, e-posta, telefon ve kullanıcı adı gibi bilinen biçimleri azaltır. Serbest metindeki bütün kişisel bilgiler otomatik olarak yakalanamayabilir. Yayımlanan incelemeler kaynak yorumların kısa, anonim özetlerini kullanır.

## Kullanılmaması gereken durumlar

Kredi, işe alım, hukuki karar veya benzeri yüksek etkili değerlendirmelerde tek başına kullanılmamalıdır. Bir yoruma verilen puan kişinin duygusal durumunu veya niyetini doğrulamaz.
