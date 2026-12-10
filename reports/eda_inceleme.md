# Keşifsel veri analizi

103.920 ham kayıtta 4 boş, 245 kısa ve 85 uzun metin bulundu. 180 yinelenen yorum grubunda etiketler çeliştiği için 605 satır çıkarıldı. Kalan 1.781 tekrar da çıkarılarak 101.200 kullanılabilir yorum elde edildi. [Veri parmak izleri](data_manifest.json)

| Bölüm | Olumsuz | Nötr | Olumlu | Toplam |
| --- | ---: | ---: | ---: | ---: |
| Eğitim | 3.044 | 2.246 | 7.510 | 12.800 |
| Doğrulama | 380 | 281 | 939 | 1.600 |
| Test | 381 | 281 | 938 | 1.600 |

Eğitim bölümünün %58,7’si olumlu, %17,5’i nötr. Sınıfların eşit ağırlıkla değerlendirilmesi için ana ölçüt olarak makro-F1 kullanıldı. [Dağılım grafikleri](figures/eda.png)

## Rastgele seçilmiş 20 eğitim yorumu

Seed 42 ile alınan rastgele örnekleme ait özetler. Metinler yeniden ifade edildi. İlk sütun, temizlenmiş kaydın parmak izinden ilk 10 karakteri gösterir.

| Kayıt | Etiket | İçerik özeti | Gözlem |
| --- | --- | --- | --- |
| 4d804b2ba6 | Nötr | Beklenenden ince olmasına rağmen ürünü beğeniyor. | Karışık duygu. |
| 620caacf8b | Olumsuz | Fiyatı aşırı yüksek buluyor. | Kısa ve açık olumsuzluk. |
| 1cffd90bb1 | Olumlu | Çocuklara aldığı üründen memnun ve kendisi için de almayı düşünüyor. | Tekrar satın alma niyeti ve emoji. |
| abadab6e2d | Olumsuz | Ekran arızalı gelmiş. Hızlı iadeden ve hizmetten memnun. | Hizmet olumlu, ürün olumsuz. |
| 826139dbf2 | Olumlu | Kitabı ve paketlemeyi beğeniyor. | İki olumlu ayrıntı. |
| a9913606c2 | Olumlu | Montu fiyatına göre çok iyi ve kışa uygun buluyor. | Birden fazla olumlu ifade. |
| 5a12f6124e | Olumlu | İndirimde aldığı çocuk ürününü sağlam buluyor. | Ürüne yönelik açık övgü. |
| 53d6841119 | Olumlu | Benzer fiyatlı ürünlere göre daha iyi buluyor ve bedenden memnun. | Fiyat kıyaslaması ve olumlu ayrıntı. |
| 2e88f8329f | Olumlu | Ürün fotoğrafa uygun gelmiş, paketleme özensizmiş. | Olumlu etiket içinde olumsuz yön var. |
| 638f1454a6 | Olumlu | Ses kalitesini ve dışarıya az ses vermesini beğeniyor. | Teknik özellik övgüsü. |
| d3f1393b6d | Olumlu | Markanın kalitesine kısa bir gönderme yapıyor. | Bağlama dayanan kısa övgü. |
| 3285d228c0 | Olumlu | Kaliteyi ve duruşu övüyor, bir beden küçük almayı öneriyor. | Olumlu duygu yanında beden uyarısı. |
| c355ce20a7 | Olumlu | Ürünü beğenip teşekkür ediyor. | Açık olumlu duygu. |
| fbf1cb522a | Olumsuz | Fiyat değişikliğinden dolayı üzgün. | Yazım farkıyla ifade edilen olumsuzluk. |
| 15c75dcf92 | Olumlu | Teslimattan ve emziğin işe yaramasından memnun. | Teslimat ve kullanım olumlu. |
| d6d3064a37 | Nötr | Tartıyı beğeniyor, yağ ölçümünü güvenilir bulmuyor. | Karışık duygu ve Türkçe karakter eksikliği. |
| 1131bb6c3a | Olumsuz | Sipariş ettiğinden farklı beden gelmiş. | Şikâyet, duygu sözcüğü dolaylı. |
| 3972a997a0 | Olumlu | Hediyenin renginden, dokusundan ve kalıbından memnun. | Açık ürün memnuniyeti. |
| 10eb17e7d1 | Olumlu | Paketlemeyi ve kargoyu övüyor, ürünü tekrar satın aldığını söylüyor. | Marka ve tekrar alışveriş ipuçları. |
| cd53c6a401 | Nötr | Ürünü beğeniyor fakat promosyon hediyesi gelmediği için puan düşürüyor. | Ambalaj dışındaki deneyim puanı etkiliyor. |

Nötr kayıtlar, bu örneklemde düz bilgi cümlelerinden çok birden fazla yönü farklı değerlendiren yorumlar içeriyor. Bir sonraki etiketleme turunda düşük puanla gelen olumlu ifadeler ve üç yıldızlı karışık yorumlar ayrı ayrı gözden geçirilebilir.
