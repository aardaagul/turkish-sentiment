# Hata analizi

ELECTRA-small, 1.600 test yorumunda 282 yanlış tahmin yaptı. Bu hatalar arasından seed 42 ile rastgele seçilen **36 örneği** tek tek inceledim. İlk sütundan sonraki kısa parmak izi, aynı yorumu yerel deneyde bulmaya yarar. Özetler özgün yorumların yeniden ifade edilmiş hâlidir.

## Hangi sınıflar karıştı?

En sık hata **nötr → olumlu** oldu (79). Model, nötr etiketli karışık yorumlarda övgüye daha fazla ağırlık verebildi. Diğer sık yönler **olumlu → nötr** (63) ve **nötr → olumsuz** (53). Model nötr etiketli 281 yorumun 149’unu doğru buldu. Bu sınıfta recall yaklaşık %53. [Karışıklık matrisleri](figures/confusion.png)

İncelenen örneklerde 13 karışık duygu, 7 olası etiket gürültüsü, 6 dolaylı ifade, 5 kısa bağlam, 4 olumsuzluk, 1 yazım gözlendi. Her kayda baskın bir kategori atandı. Bu sayılar 36 kaydın nitel incelemesine aittir.

## İncelenen yorumlar

| # | Kayıt | Etiket → Tahmin | Hata türü | İçerik özeti |
| ---: | --- | --- | --- | --- |
| 1 | `623dd885a9` | Nötr → Olumlu | Yazım | Yoruma bir kalite ifadesi eşlik ediyor, ilk kelimeler hatalı veya eksik. |
| 2 | `4fad36545d` | Nötr → Olumlu | Kısa bağlam | Ürünün anlatıldığı gibi olduğunu söylüyor. |
| 3 | `00c859c2ec` | Nötr → Olumlu | Olası etiket gürültüsü | Saç şekillendirme sonucunu övüyor ve kullanım öneriyor. |
| 4 | `b9591be8e0` | Nötr → Olumlu | Olası etiket gürültüsü | Ürünü hem güzel hem kaliteli buluyor. |
| 5 | `327f9e262d` | Olumlu → Nötr | Dolaylı ifade | Ürünün bazı bedenlerde yeterli destek vermeyebileceğini belirtiyor. |
| 6 | `1858c5b2c5` | Olumlu → Olumsuz | Olası etiket gürültüsü | Fırının eşit pişirmediğini söylüyor, ürünü iade etmeyi planlıyor. |
| 7 | `26ac92d208` | Nötr → Olumlu | Karışık duygu | Ürünü beğeniyor, gelen numaranın büyük olmasından yakınıyor. |
| 8 | `8e40aa6a50` | Nötr → Olumlu | Karışık duygu | Görünüşü beğeniyor, siparişten farklı numara geldiğini söylüyor. |
| 9 | `8ab7f76bbf` | Olumlu → Nötr | Karışık duygu | Performansı beğeniyor, stok soğutucuyu yetersiz buluyor. |
| 10 | `edc11c7cd5` | Nötr → Olumlu | Kısa bağlam | Ucuz seçenekler arasında kullanılabilir buluyor. |
| 11 | `e9be01b97b` | Olumsuz → Olumlu | Dolaylı ifade | Siparişten farklı marka gelmiş. |
| 12 | `4da71a011d` | Olumsuz → Nötr | Karışık duygu | Işığı beğeniyor, ayak ve telefon tutucusundan şikâyet ediyor. |
| 13 | `c66248fdce` | Olumlu → Nötr | Karışık duygu | Dokuyu beğeniyor, yanlış renk gönderilmiş. |
| 14 | `3975f494d9` | Olumsuz → Nötr | Dolaylı ifade | Kutusu olmadan geldiği için ikinci el olabileceğinden şüpheleniyor. |
| 15 | `27c1b1ba67` | Nötr → Olumlu | Olumsuzluk | Fiyat ve protein oranını beğeniyor, tadı beğenmiyor. |
| 16 | `be6a6d1a1b` | Olumsuz → Olumlu | Dolaylı ifade | Ürün çiftinin tekinde taklit şüphesi var. Değişim istiyor. |
| 17 | `cdb39e7ded` | Nötr → Olumlu | Karışık duygu | Resimli içeriği beğeniyor, uygun iğne gönderilmemiş. |
| 18 | `a43b92af9f` | Olumsuz → Olumlu | Olumsuzluk | Otomatik kapanma bulunmadığını ve tabanın ayrılabildiğini belirtiyor. |
| 19 | `64f6b15453` | Olumlu → Olumsuz | Dolaylı ifade | Yeni ürünün eski bir ihtiyacı ortadan kaldırmasını övüyor. |
| 20 | `c71eb6c317` | Olumsuz → Nötr | Olumsuzluk | İşe yarayacağını ummuş fakat ürünü işlevsiz buluyor. |
| 21 | `1faa9d9aa0` | Nötr → Olumlu | Olası etiket gürültüsü | Ürünü beğendiklerini açıkça belirtiyor. |
| 22 | `64bf4c3f23` | Nötr → Olumlu | Karışık duygu | Rahatlığından memnun, ışıkların çalışmamasından şikâyetçi. |
| 23 | `2a66dc70e9` | Nötr → Olumsuz | Olası etiket gürültüsü | Kablosuz bağlantı kopuyor ve ürün kullanılamıyor. |
| 24 | `1815c4c803` | Nötr → Olumlu | Karışık duygu | Ürünün görünümünü beğeniyor, üç farklı boy geldiğini söylüyor. |
| 25 | `54326ed0d1` | Olumlu → Olumsuz | Kısa bağlam | Jelatinin üzerinde olduğundan söz eden parçalı bir yorum. |
| 26 | `8dc6946e2e` | Olumsuz → Olumlu | Kısa bağlam | Markanın adına kısa bir gönderme yapıyor. Tonu bağlama bağlı. |
| 27 | `bde8ea497b` | Olumsuz → Olumlu | Olası etiket gürültüsü | Yedek ürünü alıştığı markadan almış, paketlemeyi beğeniyor. |
| 28 | `5bf32e9523` | Olumsuz → Olumlu | Olası etiket gürültüsü | Boyama kitabının sadeliğini ve tekerlemelerini övüyor. |
| 29 | `e5f15ef4e3` | Olumlu → Nötr | Karışık duygu | Kalıp ve kargo olumlu, sonradan düşen fiyat ve yıpranmış kutu olumsuz. |
| 30 | `0fc672d8f3` | Nötr → Olumlu | Karışık duygu | Oyun kodu henüz gelmemiş. Yakında kullanmayı umuyor. |
| 31 | `4c2405b92a` | Olumsuz → Nötr | Karışık duygu | Kesimi beğeniyor, kumaşı kötü buluyor. |
| 32 | `9a6ef2f9e7` | Olumsuz → Olumlu | Olumsuzluk | Tek kelimelik yorumda olumsuzluk, sözcüğün yapısında. |
| 33 | `ecfdde9160` | Olumsuz → Olumlu | Kısa bağlam | Fotoğrafa uyduğunu ve küçük evlere uygun olduğunu söylüyor. |
| 34 | `84dfbe741b` | Olumlu → Nötr | Karışık duygu | Ürünü övüyor, etiketlerin ıslanınca atabileceğini belirtiyor. |
| 35 | `379aeb58f1` | Olumsuz → Nötr | Dolaylı ifade | Kalın ip ve düşük gramaj nedeniyle az miktarda örgü yapılabildiğini söylüyor. |
| 36 | `1fda0e36f4` | Nötr → Olumsuz | Karışık duygu | Düşük gecikmeyi beğeniyor, teslimat ve ses dengesinden şikâyetçi. |

## Olumsuzluk, ironi ve kısa bağlam

Aşağıdaki cümleler test kümesinden bağımsız olarak yazıldı. Beklenen etiket insan yorumuna dayanıyor. Tablo, üç eğitilmiş modelin bu cümlelere verdiği gerçek çıktıları gösteriyor.

| Cümle | Beklenen | TF-IDF + LR | TF-IDF + SVM | ELECTRA-small |
| --- | --- | --- | --- | --- |
| Kötü değil. | Olumlu | Olumsuz | Nötr | Nötr |
| Güzel değil. | Olumsuz | Nötr | Nötr | Olumsuz |
| Harika, kutu bile ezik geldi. | Olumsuz | Olumlu | Olumlu | Nötr |
| Güzel ama bu fiyata değmez. | Olumsuz | Nötr | Nötr | Nötr |
| Ürün bugün teslim edildi. | Nötr | Olumsuz | Olumsuz | Olumsuz |
| Kolay kuruldu, çok memnunum! | Olumlu | Olumlu | Olumlu | Olumlu |

ELECTRA-small açık olumsuzlamayı ikinci örnekte yakaladı. İlk örnekteki yumuşak övgüyü nötr yorumladı. İroni örneğinde üç model de şikâyeti kaçırdı. İlk iyileştirme olarak 3 yıldızlı örneklerden tabakalı bir küme alınabilir ve iki değerlendirici karışık duygu ile nötr bilgiyi ayrı ayrı işaretleyebilir. Olumsuzluk, örtük şikâyet ve ironi için bağımsız kısa cümleler de bir sonraki sürümde sabit bir tanı kümesi olarak kullanılabilir.
