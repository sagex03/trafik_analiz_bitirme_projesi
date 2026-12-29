# Proje kabul kontrol listesi

Bu liste uygulama işlevlerini, ölçüm kanıtlarından ayrı tutar. Bir özellik ekranda çalışıyor olsa bile ilgili başarı ölçütü temsil edici etiketli veride ölçülmediyse ölçüm maddesi tamamlanmış sayılmaz.

## Beklenen web uygulaması

- [x] MP4/MOV/AVI video seçme, ilk kare inceleme, tam video tespit/takip ve işlenmiş video üretme.
- [x] Otomobil, kamyon, otobüs, motosiklet+sürücü ve yaya sınıflarını uygulama hattında gösterme; iz sınıfını ve kimliğini video boyunca sabitlemeye çalışma.
- [x] ByteTrack, yönlü sayım çizgisi, sol/sağ görüntü bölümü ve aralıklı araç yoğunluğu.
- [x] Gerçek kayıt başlangıç saati girildiğinde saat başına hizalanmış araç yoğunluğu; yakınlaşma/ani durma/ters yön adaylarının ayrı renklerle saatlik özeti (yakınlaşma yokken de gösterilir; kayıt saati tüm yoğunluk aralıklarında girilebilir).
- [x] Ani durma, ters yön ve zamansal yakınlaşma adayları; JSON raporu ve aday klibi inceleme akışı.
- [x] YOLO26s / RT-DETR-L seçimi, karşılaştırma tablosu ve RTX 2050 üzerinde zorunlu GPU davranışı.
- [x] FPS ve donanım bilgisini analiz raporuna ekleme.
- [~] Tespit/sınıf eşleştirmesi farklı kamera, uzaklık ve örtülme koşullarında hâlâ hata yapabilir; yazılımsal filtreler iki tam MOT17 yaya sahnesinde ve iki dar motosiklet pilotunda önce/sonra ölçüldü; kazanç sınırlı, bazı yanlış eşleşmeler arttı. Son motosiklet boşluk/çift-ID düzeltmesi 9 yaklaşık karede IDF1 1,000/HOTA 0,747 verdi; ikinci dar pilot değişmedi. Kullanıcı kamerasında temsil edici tam test hâlâ eksik.

## Başarı ölçütleri için kanıt

| Ölçüt | Şu anki kanıt | %100 için gereken |
|---|---|---|
| mAP@50 | **Ölçüldü:** MIO-TCD'nin 110.000 resmî etiketli train görüntüsünden sabit 22.000 görüntülük holdout. YOLO26s=0,333, RT-DETR-L=0,493; ayrı 4.000/1.000 eğitim/iç doğrulama ile uyarlanmış aday=0,777 (farklı kamera takibinde gerilediği için genel model olarak kabul edilmedi); beş sınıf ve sınıf başına AP/F1 raporlandı. Uygulamada ayrı trafik kamerası paneli var. | Veri kümesi kamera bazlı grup ayrımına izin vermediğinden kamera-bağımsız genelleme kanıtı değil. Düşük yaya/motosiklet skorları ve son kullanıcı videosu kapsamı için ayrıca test gerekir. |
| IDF1 / HOTA | UA-DETRAC **test** bölümünde 1.490 araç karesi/44 iz için IDF1=0,802, HOTA=0,691 (otomobil/van+otobüs); MOT17'de iki yaya sahnesinin 1.650 karesi/145 izi için IDF1 ve HOTA 640/1280 px'te ölçüldü. KITTI'de 717 kare/4 kamyon izi iki modelle ölçüldü: YOLO IDF1 0,071/0,311; RT-DETR 0,266/0,361. Bu hareketli kamera tanılamasıdır; geniş sabit-kamera kanıtı değildir. VisDrone iki tam drone kavşak sekansında 417 kare/33 motosiklet izi/4.036 kutu da ölçüldü: 640 px YOLO IDF1=0,200/0,000, RT-DETR=0,211/0,162; 1280 px YOLO iyileştirmedi. Temel modellerin başarımı düşük. | Motosiklet/kamyon iz anotasyonlu, kullanıcı kamerasına yakın bağımsız test; ikinci anotatörle örnek denetimi. |
| Risk precision / recall / F1 | Roundabout-TAU üzerinde klip/olay penceresi F1 ölçümleri var. Web arayüzünde yakınlaşma (iki nesne), ani durma ve ters yön (tek nesne) için bağımsız tür/kimlik/zaman etiketleme, kalıcı JSON ve tür bazında/genel ölçüm var. Eski etiketlerin yalnız yakınlaşma kapsamı korunur. Tüm yakınlaşma bölümleri artık dışa aktarılır; referans-ID/zaman üzerinden FN ve yinelenen FP sayan değerlendirme aracı hazır (PAIR_RISK_PROTOCOL.md). Yakınlaşma filtresi denemeleri ayrık holdout'ta iyileşme göstermedi. | Gerçek video üzerinde tehlikeli/tehlikesiz nesne çifti ve zaman aralığı etiketleri; tahmin edilmeyen olayların da sayılabildiği bağımsız test. |
| FPS | RTX 2050 üzerinde örnek gerçek videoda tam analiz hattı ölçüldü. | Ölçüm koşulunu belirten rapor mevcut; daha uzun ve farklı çözünürlükte videolar için ek performans örnekleri yararlı. |

25 Aralık kaynak denetimi ve gerçek videonun kesintisiz kör inceleme iş sırası: `RISK_REFERANS_KAPSAMI.md`, `data/evaluation/risk_review_queue_2026_12_25.json`. Bu dosya **etiketli referans değildir**; dört aralığın hiçbiri tam incelenmiş sayılmıyor. Kaynak taraması üç türün nesne kimlikli ve tam normal zamanlı kabul verisini sağlamadı. Risk kabul maddesi açık, genel planlama yüzdesi bu adımla artmadı.

## Sıradaki kabul engelleri

1. Mevcut MOT17 yaya, KITTI kamyon ve VisDrone motosiklet tanılamalarından sonra, sabit kullanıcı trafik kamerasına yakın motosiklet/kamyon verisinde başarımı iyileştirip uygulama filtrelerini doğrulamak; farklı kamera ve kullanıcı videosunda IDF1/HOTA ölçmek ve örnek etiketleri ikinci anotatörle denetlemek.
2. Riskli olay ve normal yakınlaşmalar için nesne-çifti/zaman anotasyonu oluşturup aday olmayan zamanları da içeren risk precision/recall/F1 ölçmek.
3. MIO-TCD'de düşük kalan yaya/motosiklet tespitini ve kullanıcı videolarındaki görünür hataları daha geniş, kamera-ayrık değerlendirmede incelemek.
4. Tehlikeli yakınlaşma ve şerit/yol kalibrasyonu için kamera tabanlı ölçüm doğrulamasını tamamlamak; yanıltıcı iyileşmede varsayılanları değiştirmemek.

**Mevcut genel ilerleme tahmini: yaklaşık %98 (25 Aralık, çıktı/ölçüm ayrımı doğrulandı).** Beş sınıflı trafik mAP@50 ve 640 px ayarı ölçüldü; takip kanıtı iki UA-DETRAC trafik sahnesi (1.490 kare, 44 araç izi) ile iki MOT17 yaya sahnesini (1.650 kare, 145 iz) kapsıyor. Web uygulamasına isteğe bağlı 1280 px yalnız-yaya ikinci geçiş eklendi; ölçümlerde IDF1/HOTA artarken yanlış izlerin de arttığı için varsayılan kapalı. Örnek video analizleri dondurulmuş değerlendirme tahminlerinin üzerine yazmıyor; iki gerçek GPU çalıştırmasında altı ölçüm JSON'unun SHA256'sı korundu. Zayıf motosiklet/kamyon başarımının iyileştirilmesi ve sabit kullanıcı kamerasında doğrulanması (VisDrone'da 33 motosiklet, KITTI'de 4 kamyon izi ölçüldü), nesne-çifti risk precision/recall/F1 ve ölçülü yol kalibrasyonu açık; bu yüzden %100 değil. Bu yüzde iş planı tahminidir, model doğruluğu değildir.


## 25 Aralık 2026 son kabul denetimi

Gerçek Streamlit dosya yükleyicisiyle 251 kare RTX 2050'de işlendi (45,32 FPS). Dosya değiştirme/kaldırma eski sonuç ve indirme kontrollerini temizliyor; bozuk videoda analiz kapalı. Kanıt: `data/evaluation/upload_acceptance/check.json`. Bu bileşen kontrolü işletim sisteminin yerel dosya seçicisini sınadığını iddia etmez. Tarayıcıda analiz/rapor indirme ayrıca önceki kayıtta doğrulandı.

Özgün altı çalışma ve web çıktısının kanıt/kapsam eşlemesi `data/evaluation/acceptance_audit.json` içinde. Bu denetim %100 onayı vermedi:

- Bağımsız tam-aralık risk referans dosyası: **0**. Sentetik kontroller gerçek risk P/R/F1 değildir.
- Kullanıcı kamerasının tam beş sınıf etiketleme incelemesi: **tamamlanmamış**; `human_reviewed=false`, `labels_complete=false`. Kısa motosiklet pilotu veya kamu veri kümesi bu kameranın tam kapsamlı kabulü değildir.
- Fiziksel yol ölçümü: **yok/doğrulanmamış**; kullanıcı gerçek mesafeyi bilmediğini bildirdi, `field_measurement_verified=false`.

Bu üç dış kanıt gelmeden sonuçlar nihai kabul sayılmaz. Eksik gerçek veriyi tahmin kutuları, yaklaşık boyut veya tekrarlanan yazılım testleriyle doldurmayın. Genel %96 tahmini bir planlama tahminidir; bu dış koşulların sağlandığını göstermez.


## 25 Aralık 2026 — bulunan bağımsız kamu kaynakları

- **CADP 001407:** resmî 221 görüntü ve insan/VATIC anotasyonları indirildi; 20 görünür iz/3.549 kutu, otomobil+otobüs+yaya. RTX2050, 640 px: ham IDF1/HOTA=0,6872/0,6371; uygulama=0,7232/0,6468. Tek sekans; beş sınıfın veya kullanıcı videolarının nihai kabulü değildir. `data/evaluation/public_references/cadp_summary.json`.
- Resmî **Colliding** özniteliği iki nesnenin 96–130 kaynak kareleri arasındaki fiziksel çarpışmasını veriyor. Çift, uygulama izlerine global kutu eşleşmesiyle bağlandı. Özgün FPS bilinmediğinden saniye cinsinden bağımsız referans diye içe aktarılmadı. 20/25/30 FPS duyarlılık incelemesinde bu çiftin puanı 38/41/42; 60'a ulaşmıyor. Bu kaynak tüm yaklaşma/ani durma/ters yön risk P/R/F1'ini kapatmaz.
- **UTFPR Set01_video01:** yazarların gerçek yol üzerindeki 2,0×4,8 m ölçüm alanları, resmî görüntü ve bağımsız indüktif döngü hız etiketleri bulundu. Makaledeki 30,15 FPS esas alınarak ilk 360 kare sessiz klip hazırlandı. Köşeler resmî çizimden sayısallaştırıldı. 9 uygun hız referansının 8'i eşleşti; bu 8'de MAE=1,1403 km/sa, bias=-0,7463 km/sa; 8/8 hata [-3,+2] km/sa aralığında. 1 eşleşmeyen araç hata ortalamasına dahil değildir. Hiçbir hız/ölçek parametresi sensör etiketlerine uydurulmadı. `utfpr_speed_check.json`, `utfpr_calibration.json`, `utfpr_sources.json`.
- Web'de yeni bağımsız kaynak paneli, JSON raporu, işlenmiş videolar ve **Ölçülü örnek: UTFPR yol kamerası (12 sn)** seçeneği var. Hazır 3 bölgeli kalibrasyon yalnız tam video SHA'sı eşleştiğinde yüklenir. Her şeridin koordinatı bağımsız; şeritler arası risk mesafesi doğrulanmış değildir. Gerçek Streamlit testinde kaynak değiştirilince hazır kalibrasyonun kaldırıldığı doğrulandı.
- Önceki 'fiziksel ölçü yok' saptaması **eski kullanıcı videoları** için geçerlidir. Artık kamuya açık ölçülü bir kamera ve küçük bağımsız hız deneyi vardır. Bu veri, farklı kameranın geometrisini veya tüm risk türlerinin doğruluğunu kanıtlamaz. `field_measurement_verified=false` korunur; `source_dimensions_measured=true` yalnız eşleşen yayımlanmış kaynağın boyutlarını belirtir.

Genel %97 bir planlama tahminidir. Kalan başlıklar: üç risk türü için uygun tanımlı ve zaman tabanı doğrulanmış bağımsız test, zayıf sınıf/kamera takip başarımı ve özgün kullanıcı kameralarının temsil edici kabulü. Yeni kaynaklar somut ilerlemedir; %100 kabul değildir.


## 25 Aralık 2026 — risk ölçeği ve OTA sonucu

- Aynı hareketin yalnız görüntü boyutu yüzünden farklı risk kararı vermesine yol açan sabit piksel eşikleri düzeltildi. 33 gerçek pencerede 180p/1080p kimlik-zaman-puan imzaları aynı, önceki 1080p sonuçları korunuyor. GPU720p251kare kontrolü ve kalibrasyonlu1080p rapor aktarımı geçti.
- OTA'da 21 olay ve 12 normal-kabul bağlam ölçüldü. Kaynağın tezine göre etiketler model-sıralı aday havuzundan insan incelemesiyle geliyor; tam video incelemesi değil. Kutular/kimlikler sağlayıcının modeli; sert fren tam durma etiketi değil; çiftin ikinci kimliği yok. Bu yüzden sonuç yaklaşık tanılama, nihai bağımsız risk kabulü değildir.
- Ana eşiği30/zamanIoU≥0,1 ile etkileşim2TP/470FP/6FN, tersyön0/31/7, sertfrenvekili0/111/6. Başarım yetersiz. Yerel yön denemesi yeterli iyileşme vermediğinden reddedildi. Genel planlama tahmini %97; %100 kabul yok. Ayrıntı: `data/evaluation/ota_risk/README.md`.


## 25 Aralık 2026 — çıktı ve değerlendirme ayrımı

Web uygulamasının örnek video çalıştırmaları daha önce `data/evaluation/` içindeki
aynı modelin tahmin JSON'unu yeniden yazabiliyordu. Şimdi her çalışma ayrı
`runs/analyses/` dosyası oluşturuyor; karşılaştırma girdileri değişmiyor.
İki gerçek RTX2050 çalıştırmasında iki benzersiz çıktı, altı eski ölçüm JSON'u
için aynı SHA256 ve JSON indirme kontrolü doğrulandı. Kanıt:
`data/evaluation/sample_output_isolation_check.json`.

Bu tamamlanan yazılım bütünlüğü adımıyla **planlama tahmini yaklaşık %98**.
Risk P/R/F1, düşük motosiklet/kamyon başarımı veya özgün kameranın saha ölçüsü
bu adımda iyileşmedi; %98 bir doğruluk metriği ya da nihai kabul değildir.

## 25 Aralık 2026 — güncel risk karşılaştırması

Önceki 0/31/7 ters yön sonucu, uzun görünmezlik boşluğu düzeltmesinden önceki
tarihsel ölçümdür. Aynı 33 OTA penceresinde güncel varsayılan yöntem
**0 eşleşen / 18 eşleşmeyen / 7 kaçırılan** sonucunu verdi. Ayrı 27 pencere
karşılaştırmasında varsayılan yöntem **0/15/7**, isteğe bağlı kamera referansı
**4/6/3**. Farklı pencere kümelerindeki 18 ve 15 doğrudan karşılaştırılamaz.
Etiketler kısmi; yedi etiketli olayın varsayılan yöntemde kaçması nedeniyle
risk başarımı kabul maddesi açık kalır. Web arayüzü artık eski ölçüm dosyasını
güncel kod/veriyle uyuşmazsa göstermez.

## 25 Aralık 2026 — ROCO çatışma kaynağı uygunluk kontrolü

ROCO resmî örneğinin 101 etiketli çatışması ve 8.080 yörünge karesi
doğrulandı; 98 yakın tehlike, 3 kaza var. Kaynak yalnız seçilmiş pozitif
olayları içerir, 10 olayın çift kimliği eksiktir ve video kutuları yoktur.
Dolayısıyla üç risk türünün bağımsız precision/recall/F1 kabulünü tek başına
sağlamaz. Kaynak ayrıntısı `data/evaluation/roco_source_audit.json` içindedir.

ROCO üzerinde yakınlaşma kuralı pilotu ayrıca çalıştırıldı. 89 görünür etiketli
çiftin hiçbirinde olay anı ±2/±5 saniyede doğrulanmış alarm yok; 13 çiftte tekil
kare puanı ≥30 olsa da üç karelik süreklilik sağlanmadı. 2,5 FPS'te matematiksel
olarak erişilemeyen eski süreklilik penceresi düzeltildi; sonuç yine sıfırdır.
Bu pozitif olay örneği normal aralıkları eksiksiz etiketlemediğinden 0/89,
uygulamanın bağımsız video recall değeri değildir. Ayrıntı
`ROCO_YAKINLASMA_INCELEMESI.md`; risk kabul maddesi açık.

## 26 Aralık 2026 — gerçek video ve isteğe bağlı 1280 px kontrolü

- Gerçek 31 saniyelik video tarayıcıda GPU ile işlendi, MP4 gözle incelendi. 640 px'te motosiklet sürücüsünün yaya etiketlendiği bir sahne bulundu. Aynı sahnenin 60 karesinde isteğe bağlı 1280 px modu motosikleti 36 karede buldu ve yaya etiketini kaldırdı; 640 px modu 0/28 verdi. Bu dar sahne düzeltmesidir, genel motosiklet başarımını kapatmaz.
- Risk olaylarının bağımsız tam etiketleri, temsil edici beş sınıf ve takip kabulü ve kullanıcının kamera geometrisi açık. **Genel ilerleme yaklaşık %98** (iş planı tahmini); risk F1 veya %100 kabul değildir.

## 26 Aralık 2026 — 1 ve 2 numaralı açık maddelerin durumu

1. **Kısmi:** Aynı gerçek videoda 640/1280 YOLO ve RT-DETR-L tam koşuları karşılaştırıldı. İsteğe bağlı 1280 px modu örnek motosikleti düzeltti; RT-DETR-L daha fazla motosiklet karesi buldu ama çok daha fazla kamyon etiketi ve risk adayı verdi. Geniş, bağımsız sabit kamera motosiklet/kamyon iz yer-gerçeği ve IDF1/HOTA kabulü eksik.
2. **Kısmi:** Resmî yanlış yön pozitif klibinde araç izlendi, olay kaçırıldı; döner kavşağın sağ görüntü bölgesinde akış uzlaşması yetersiz. Uygulama artık bu bölgeyi “değerlendirilemedi” diye raporluyor. Üç risk türü için tam nesne/zaman pozitif ve normal aralık etiketleri ile bağımsız precision/recall/F1 eksik.

**Genel planlama tahmini yaklaşık %98**; iki maddenin tamamlandığı veya araştırma kabulünün geçtiği söylenmiyor.

## 26 Aralık 2026 — 20 dakikalık hedefli takip ve risk pilotu

1. Sabit kullanıcı kamerasındaki sorunlu motosiklet ve bir kamyon için ham videodan 26,6–27,8 saniyede yedi kare elle kutulandı. Aynı iki fiziksel nesnenin kimliği kareler boyunca korundu; model sonuçları etiketler çizildikten sonra açıldı. Motosiklet IDF1/HOTA sırasıyla YOLO26s 640 için **0/0**, YOLO26s 1280 için **0,714/0,508**, RT-DETR-L 640 için **0,750/0,458**. Kamyonda sırasıyla **0,933/0,747**, **1,000/0,815**, **0,875/0,700**. Alanlar hedeflere sınırlı, kareler bilinen sorun bölgesinden seçilmiş ve ikinci inceleyici yok; bu sonuçlar geniş sabit kamera kabulü değildir. Dosyalar `data/evaluation/traffic_video4_tracking_manual_pilot/`.
2. Roundabout-TAU'dan seçilmiş 15,9 saniyelik C kategorili kavşak videosunun 159 karesi görsel tarandı. Kaynağın **[1,3] saniye** penceresindeki kırmızı araç ve öndeki beyaz SUV bir kişi tarafından eşlendi. Yakınlaşma için varsayılan 60 eşiği **TP 0 / FP 0 / FN 1**; aynı klipte yalnız duyarlılık denemesi olan 30 eşiği **TP 1 / FP 1 / FN 0** verdi. Gerçek olaya karşılık gelen aday 52, diğer aday 55 puan aldığından yalnızca eşik değişimi bunları ayıramaz. Kaynak sınıfı/zamanı üretilmiş geniş etiket, insan onaylı kesin olay sınırı değil. Tek seçilmiş klip ve tek inceleyicinin **F1=0,667** duyarlılık puanı proje geneli risk F1'i değildir. `data/evaluation/roundabout_tau/nearmiss_pilot.json`.

İki pilot web uygulamasında karşılaştırma tablolarına eklendi; varsayılan model veya risk eşiği değiştirilmedi. 1. madde için daha uzun ve farklı sabit kamera motosiklet/kamyon izleri ile ikinci inceleme; 2. madde için **üç risk türünde** doğrulanmış olay/normal zaman ve nesne etiketleri gereklidir. Genel **%98 iş planı tahmini** değişmedi; bu yüzde model doğruluğu değildir.
