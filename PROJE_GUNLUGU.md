# Trafik Analiz Projesi Günlüğü

Bu günlükte her tamamlanan küçük adımı, alınan kararları ve projenin yaklaşık ilerlemesini kaydedeceğiz. Yüzde, planlanan iş parçalarının ağırlığına göre yaklaşık bir değerdir; her adımda güncellenecektir.

## Proje hedefi

Trafik videosundaki araçları ve yayaları tespit edip takip etmek; sayım, yön, yoğunluk ve risk analizlerini bir web arayüzünde raporlamak.

## İş parçaları

| Parça | İçerik | Ağırlık | Durum |
|---|---|---:|---|
| 0 | Bilgisayarı ve proje klasörünü tanıma | %5 | Tamamlandı |
| 1 | Gereksinimleri netleştirme ve örnek veri kaynağını seçme | %10 | Tamamlandı |
| 2 | Python proje iskeleti ve video açma | %10 | Tamamlandı |
| 3 | İlk nesne tespiti | %15 | Tamamlandı |
| 4 | Nesneleri video boyunca takip etme | %15 | Takip çalışıyor; iki seçilmiş motosiklet IDF1 pilotunda modeller kıyaslandı; çok sınıflı/çok sahneli HOTA veya geniş IDF1 değerlendirmesi kaldı |
| 5 | Sayım, yön ve yoğunluk analizi | %15 | Devam ediyor: ayarlanabilir eğik çizgi sayımı ve zaman/sol-sağ yoğunluğu var; bir kısa klipte 2/2 sınırlı görsel olay audit’i; daha uzun kör geçiş doğrulaması ve şerit geometrisi kalibrasyonu kaldı |
| 6 | Riskli olayları ve risk puanını hesaplama | %15 | Devam ediyor: yakınlaşma, ani durma ve ters yön adayları var; train eşiği kalibrasyonu, zamansal süreklilik ve çok bölgeli yol düzlemi dönüşümü var; nesne çifti yer-gerçeği ve yanlış alarm azaltma kaldı |
| 7 | Web arayüzü ve analiz raporu | %10 | Devam ediyor: video analiz/rapor arayüzü, ortak COCO ölçüm tablosu ve YOLO26s/RT-DETR-L model seçimi hazır; son rapor ve son düzenlemeler kaldı |
| 8 | Ölçüm, karşılaştırma ve son düzenlemeler | %5 | COCO val2017 mAP@50, ortak iki-sınıf trafik mAP@50, Roundabout-TAU risk akışı ve iki gerçek trafik videosunda sınırlı IDF1/hız pilotu kıyaslandı; kapsamlı beş-sınıf trafik tespit kümesi ve HOTA kaldı |

## İlerleme

**Güncel genel ilerleme: yaklaşık %96.** Güncel kanıt ve açık maddeler `KABUL_KONTROL_LISTESI.md` içindedir. İlk geliştirme tablosu tarihsel iş parçalarını gösterir; aşağıdaki son tarihli kayıtlar güncel durumu açıklar. Risk için bağımsız nesne-çifti/zaman etiketleri, motosiklet/kamyon için geniş iz değerlendirmesi ve ölçülü yol kalibrasyonu hâlâ açık.

## %100 kabul kontrolü

| Gereksinim | Şu anki kanıt | %100 için kapanış koşulu | Durum |
|---|---|---|---|
| Trafik videosunda 5 hedef sınıfı tespit etme | COCO'da 5 sınıflı mAP@50; gerçek trafik videosunda ortak otomobil+otobüs mAP pilotu | Aynı trafik karelerinde car, truck, bus, motorcycle, person eksiksiz etiketli daha geniş mAP@50 | Kısmi |
| Nesneleri videoda kimlikleri koruyarak takip etme | ByteTrack web akışı; seçilmiş motosiklet karelerinde IDF1 pilotları | Birden çok gerçek sahne ve sınıfta yeterli kapsamlı IDF1 veya HOTA | Kısmi |
| Geçiş sayısı, yön ve yoğunluk | Eğik çizgi akışı GPU’da çalıştı; `traffic_video3` için sınırlı görsel audit 2/2 olayı eşleştirdi | Daha uzun ve kör/eksiksiz etiketli videolarda geçiş/yön doğruluğu, gerçek ölçülere dayalı yol/şerit kalibrasyonu | Kısmi |
| Ani durma, ters yön ve tehlikeli yakınlaşma | Aday hesapları ve train/ayrık holdout olay penceresi precision/recall/F1 | Nesne-çifti etiketleri ve yanlış alarmı kabul edilebilir bağımsız risk değerlendirmesi | Kısmi |
| Saatlik yoğunluk ve risk raporu | Web grafiği, zaman aralığı seçimi, JSON raporu | Gerçek başlangıç zamanı varsa saat dilimine bağlama; olmayan videoda göreli zaman olduğunu açık belirtme | Kısmi |
| Farklı modelleri karşılaştırma | YOLO26s ve RT-DETR-L için COCO, trafik pilotu ve GPU FPS sonuçları | Aynı geniş, tüm sınıfları etiketli trafik testinde aynı ölçütlerle kıyas | Kısmi |
| Video yüklenen web uygulaması ve GPU hattı | Streamlit video yükleme/analiz, GPU zorunluluğu ve gerçek videolarda uçtan uca analiz; indirilebilir rapor | Tamamlandı; son kabul akışında regresyon kontrolü korunacak | Tamamlandı |

Bu tablo ilerlemeyi mevcut kanıta göre takip eder; dar pilotları geniş proje doğrulaması gibi saymaz. Bütün satırlar kapatılmadan %100 ilan edilmeyecek.

### 2026-11-27 — Parça 0: İlk ortam kontrolü

- Proje klasörü kontrol edildi. Kaynak kod veya proje belgesi henüz bulunmuyor.
- Python 3.12.3 kurulu.
- `.venv` adlı sanal ortam zaten mevcut; yeniden oluşturulmadı.
- Sanal ortamda yalnızca `pip 24.0` var; YOLO, OpenCV, PyTorch ve arayüz paketleri henüz kurulu değil.
- Klasör şu anda Git deposu değil.
- Bu adımda bilgisayara yeni bir paket kurulmadı.
- Sonraki küçük adım: proje için kullanılacak örnek video/veri kaynağını ve ilk hedefi belirlemek; ardından var olan ortamı yeniden kontrol ederek yalnızca gereken araçlara karar vermek.

### 2026-11-27 — Git hazırlığı

- Yerel Git deposu başlatıldı.
- `.venv/` gibi makineye özel ortam dosyalarını kaynak kodla karıştırmamak için `.gitignore` eklendi.
- GitHub CLI (`gh`) bilgisayarda mevcut; ancak kayıtlı GitHub oturumunun belirteci geçersiz. Bu yüzden henüz uzak GitHub deposu bağlanmadı.
- Sonraki küçük adım: örnek trafik videosu/veri kaynağını seçmek. GitHub bağlantısını, kullanıcı kendi hesabında oturum açtıktan sonra kuracağız.

### 2026-11-27 — Proje çalışma biçimi ve mevcut kurulumun yeniden kontrolü

- Kullanıcının öğrenme tercihi kaydedildi: açıklamalar Türkçe, sade ve adım adım olacak.
- Geliştirme divide-and-conquer biçiminde ilerleyecek; her tamamlanan parça için bu günlükte yapılanlar ve toplam ilerleme güncellenecek.
- Proje hedefleri netleştirildi: otomobil, kamyon, otobüs, motosiklet ve yaya tespiti; nesne takibi; geçiş sayısı/yön/yoğunluk; tehlikeli olay analizi; web arayüzü ve model karşılaştırması.
- Kurulum öncesi mevcut durum denetlendi: Python 3.12.3 ve `.venv` içindeki pip 24.0 mevcut. `.venv` içinde Ultralytics, OpenCV, PyTorch ve Streamlit paketleri görünmüyor.
- Bu kontrolde hiçbir paket kurulmadı.
- Parça 1, örnek veri/video henüz seçilmediği için devam ediyor. Bir sonraki adımda uygun örnek veri kaynağını seçip kullanım kapsamını netleştireceğiz.
- İlerleme %5 olarak kaldı; gereksinimlerin kaydedilmesi tek başına Parça 1'i tamamlamıyor, örnek verinin de seçilmesi gerekiyor.

### 2026-11-27 — Parça 1: İlk veri kaynağı kararı

- Ultralytics'in nesne tespiti veri kümeleri belgesi incelendi. COCO sınıfları `person`, `car`, `motorcycle`, `bus` ve `truck` hedeflerimizle örtüşüyor; COCO8 ise sadece 8 etiketli görüntüden oluşan küçük bir deneme kümesi.
- İlk kod denemesinde veri indirme yükünü küçük tutmak için **COCO8'i tespit hattını sınamak üzere** kullanacağız. Bu küme trafik videosu değildir; takip ve yoğunluk analizi başarısını ölçmek için yeterli sayılmaz.
- Gerçek yol görüntüleri ve takip değerlendirmesi için **BDD100K'yi ileride değerlendirilecek ana aday** olarak belirledik. Resmi kaynak, tüm video paketini 1.8 TB olarak listeliyor; bu nedenle tamamını indirmeyeceğiz. İleride izin/lisans ve boyut kontrolünden sonra küçük bir örnek seçilecek.
- Hedef analizde bisiklet sınıfı yerine motosiklet ve kamyon sınıflarını da içerecek şekilde sınıf eşlemesi gerekecek; yaya için veri kümesindeki `person/pedestrian` adlarını aynı kavram olarak ele alacağız.
- Hiçbir veri indirilmedi ve bilgisayara paket kurulmadı.
- Parça 1'in gereksinim ve ilk veri kaynağı alt adımı tamamlandı; gerçek videonun küçük ve uygun örneğini seçme alt adımı bekliyor. Toplam ilerleme yaklaşık **%10** (Parça 0 %5 + Parça 1'in yarısı %5).

### 2026-11-27 — Donanım ve web uygulaması hedefinin teyidi

- İşletim sistemi Linux x86_64; kullanılabilir bellek yaklaşık 25 GiB, proje diskinde yaklaşık 188 GB boş alan.
- Bilgisayarda Intel UHD Graphics ve NVIDIA GeForce RTX 2050 bulundu. Ancak `nvidia-smi` sürücüyle haberleşemedi; bu nedenle NVIDIA GPU'nun Python/PyTorch tarafından kullanılabildiği henüz doğrulanmadı.
- Proje `.venv` ortamında şu an yalnızca pip 24.0 kurulu; Streamlit, OpenCV, PyTorch ve Ultralytics hâlâ yok.
- Kullanıcı hedefi tekrar netleştirdi: teslim edilecek ürün bir **web uygulaması** olmalı. Video yükleme, analiz, takip/sayım/risk sonuçlarını gösterme ve rapor sunma uygulamanın ana kullanım akışı olacak; sadece komut satırı betiği hedefi karşılamaz.
- Bu donanım kontrolünde kurulum veya veri indirme yapılmadı. İlerleme yaklaşık %10 olarak kaldı.
- Sonraki parça: web uygulamasının sade ilk ekranı ve kullanıcı akışını tasarlamak; teknoloji kurulumu öncesinde alternatifleri ve mevcut ortamı yeniden kontrol etmek. GPU sürücüsü konusu, kurulum ihtiyacı çıkarsa ayrıca ele alınacak.

### 2026-11-27 — Parça 2: Web uygulamasının ilk ekranı

- Kurulumdan hemen önce `.venv` içinde Streamlit olmadığı yeniden kontrol edildi.
- İlk paket kurulum denemesi ağ erişimi olmadığı için başarısız oldu. Onay incelemesiyle tekrar denendi ve **Streamlit 1.67.0**, yalnızca proje `.venv` ortamına kuruldu.
- `app.py` içinde Türkçe web ekranı hazırlandı: video yükleme alanı (MP4/MOV/AVI), seçilen videonun önizlemesi ve ileride analiz sonuçlarının gösterileceği metrik alanları eklendi.
- `requirements.txt` içine kullanılan Streamlit sürümü sabitlendi; `README.md` içine uygulamayı başlatma ve durdurma adımları yazıldı.
- Bu aşamada nesne tespiti/takibi henüz bağlanmadı; metrikler yer tutucudur. Uygulama tarayıcıda henüz açılıp kontrol edilmedi.
- Parça 2'nin ilk arayüz ve video yükleme/önizleme iskeleti hazır; sonraki alt adım video dosyasının temel bilgilerini okuyup analiz akışını eklemektir. Toplam ilerleme yaklaşık **%15** (Parça 0 %5, Parça 1 yarım %5, Parça 2 yarım %5).

### 2026-11-27 — Parça 2: Tarayıcıda ilk ekranı açıp kontrol etme

- Streamlit yerel sunucusu başlatıldı ve `http://localhost:8501/` adresinde uygulama açıldı.
- Tarayıcıda uygulama başlığının, video yükleme alanının, MP4/MOV/AVI tür açıklamasının ve analiz sonuçları yer tutucularının göründüğü doğrulandı.
- Henüz video dosyası yüklenmedi; bu yüzden yükleme sonrası video önizlemesinin çalışması bu kontrolde doğrulanmadı. Tespit/takip motoru da sonraki adımlarda eklenecek.
- Uygulama şu an yerel olarak çalışır durumda. Parça 2'nin ilerlemesi yaklaşık %60; toplam proje ilerlemesi yaklaşık **%16** (Parça 0 %5 + Parça 1'in yarısı %5 + Parça 2'nin %60'ı %6).

### 2026-11-27 — Parça 2: Video temel bilgilerini gösterme

- Kurulum yapmadan önce araçlar denetlendi: sistemde FFmpeg ve `ffprobe` zaten mevcut; Python ortamında OpenCV kurulu değil.
- Yeni paket kurmadan, `ffprobe` kullanarak yüklenen videodan çözünürlük, süre ve ortalama kare hızını okuyup arayüzde gösterecek işlev eklendi. Video geçici klasörde işlenip klasör otomatik temizleniyor.
- `README.md` içine `ffprobe` kontrol komutu ve bu araç bulunmazsa kurulumdan önce durup seçenekleri değerlendirme notu eklendi.
- Örnek bir video dosyası henüz yüklenmedi; bu nedenle metadata değerleri gerçek video ile doğrulanmadı. Bu kontrol bir sonraki adımda yapılacak.
- Parça 2 yaklaşık %70; toplam ilerleme yaklaşık **%17** (Parça 0 %5 + Parça 1'in yarısı %5 + Parça 2'nin %70'i %7).
- Kod değişikliğinden sonra Streamlit sunucusu yeniden başlatıldı; güncel ekran tarayıcıda tekrar açıldı ve video seçilmemiş durumdaki sayfa hatasız görüntülendi. Dosya seçip metadata değerlerini kontrol etme adımı hâlâ bekliyor.

### 2026-11-27 — Parça 2 tamamlandı: Video yükleme, önizleme ve temel bilgiler

- Kullanıcı adına 4 saniyelik yapay bir yol sahnesi videosu oluşturuldu ve uygulamanın yerel web ekranına yüklendi. Bu test videosu gerçek trafik görüntüsü veya tespit verisi değildir.
- İlk örnek kodlama tarayıcıda oynatılmadı; aynı sahne yaygın tarayıcı uyumlu H.264 olarak yeniden üretildi. H.264 örneğinin önizlemesi tarayıcıda açıldı.
- Uygulama temel bilgileri doğru gösterdi: **640 × 360**, **4 saniye**, **15 FPS**. Dosya boyutunun küçük dosyalarda `0.0 MB` görünmesi fark edildi ve `app.py` içinde KB/MB gösterimi düzeltildi; ekranda **3.2 KB** göründüğü doğrulandı.
- Bu çalışma video yükleme, oynatma/önizleme ve metadata okuma işlevlerini doğruladı; araç/yaya tespiti henüz yapılmadı.
- Parça 2 tamamlandı. Genel proje ilerlemesi yaklaşık **%20** (Parça 0 %5 + Parça 1'in yarısı %5 + Parça 2 %10).

### 2026-11-27 — Parça 3: İlk karede YOLO nesne tespiti

- Kurulumdan önce `.venv` içinde Ultralytics, PyTorch ve OpenCV bulunmadığı kontrol edildi. İlk genel Ultralytics kurulum denemesi CUDA bağımlılıklarını da getireceği ve 539 MB'lık PyTorch paketi indireceği için durduruldu; hiçbir paket o denemede kurulmadı.
- NVIDIA sürücüsü erişilemediğinden resmî PyTorch CPU paketleri (`torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`) kuruldu; ardından `ultralytics 8.4.220` ve OpenCV kuruldu. `requirements.txt` içine sürümler ve CPU paket kaynağı kaydedildi.
- Önceden eğitilmiş küçük `yolo26n.pt` COCO modeli uygulamaya bağlandı. “İlk karede nesne tespiti yap” düğmesi; `person`, `car`, `motorcycle`, `bus`, `truck` sınıflarını filtreleyip kutulu görüntüyü ve güven değerlerini gösteriyor.
- Önce yapay yol örneğinde tespit çalıştırıldı; gerçek nesne içermediğinden 0 tespit beklenen sonuçtu. Ardından Ultralytics'in resmî örnek otobüs görüntüsünden kısa MP4 üretildi; gerçek görüntü üzerinde uygulama **1 otobüs (%89)** ve **4 yaya (%87, %86, %84, %66)** buldu.
- Tespit şu anda yalnızca videonun ilk karesinde çalışıyor. Tüm karelerde tespit/çıktı videosu ve ardından kimlik takibi henüz eklenmedi.
- Parça 3 yaklaşık %30; toplam proje ilerlemesi yaklaşık **%25** (Parça 0 %5 + Parça 1 yarım %5 + Parça 2 %10 + Parça 3'ün %30'u yaklaşık %4.5).

### 2026-11-27 — NVIDIA/PyTorch GPU erişimi sorunu çözüldü

- Önceki `nvidia-smi` kontrolündeki başarısızlık sistem sürücüsünün arızasından kaynaklanmıyordu. Kısıtlı komut sandbox'ı `/dev/nvidia*` aygıtlarını saklıyordu. Host kontrolünde NVIDIA 580.178.04 sürücüsünün yüklü olduğu, RTX 2050'nin çalıştığı ve Secure Boot'un kapalı olduğu doğrulandı; sistem sürücüsüne müdahale edilmedi.
- Proje `.venv` ortamındaki CPU PyTorch kaldırılıp host sürücüsüyle eşleşen resmî CUDA 13.0 paketleri kuruldu: `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`. Ultralytics ve YOLO model ağırlığı korundu.
- Host ortamında `torch.cuda.is_available()` True döndürdü; NVIDIA GeForce RTX 2050 adı alındı ve CUDA aygıtında hesaplama yapıldı.
- Web uygulaması artık CUDA varsa `device=0` ile RTX 2050'yi, erişim yoksa CPU'yu seçiyor. Tarayıcıdaki uygulama etiketi **NVIDIA GeForce RTX 2050** gösterdi; YOLO ilk karede yine otobüs ve yayaları tespit etti. `nvidia-smi` uygulama Python sürecini ve yaklaşık 186 MiB GPU belleği kullanımını gösterdi.
- Uygulama `127.0.0.1:8501` üzerinde yerel erişimle başlatıldı. `.gitignore` içine model ağırlıklarını ve YOLO çalışma çıktısı klasörünü ekledik.
- `requirements.txt` ve `README.md` CUDA 13.0 kurulumuna ve GPU kontrolüne göre güncellendi. İşletim sistemi seviyesinde sürücü kurulumu gerekmedi.
- Parça 3 yaklaşık %40; toplam ilerleme yaklaşık **%26**. İlk kare tespiti çalışıyor; tam video kareleri ve takip henüz eklenmedi.

### 2026-11-27 — Parça 3 tamamlandı: Videonun tüm karelerinde nesne tespiti

- Uygulamaya “Tüm videoda nesne tespiti yap” düğmesi eklendi. YOLO video akışını belleği koruyacak biçimde kare kare işliyor; işlenen kare sayısı için ilerleme çubuğu gösteriliyor.
- Her kareye tespit kutuları çizilip H.264 MP4 çıktısı oluşturuluyor. Çıktı uygulamada oynatılabiliyor ve indirilebiliyor.
- Dört saniyelik örnek videoda **60 kare** işlendi. Kareler toplamında **60 otobüs kutusu** ve **240 yaya kutusu** bulundu. Bu değerler karelerdeki kutu adetleridir; aynı nesne her karede yeniden sayılır.
- İşlem donanımı ekranda **NVIDIA GeForce RTX 2050** olarak gösterildi. Kutulu sonuç videosu tarayıcıda görüntülendi.
- İlk kare hızlı tespit düğmesi de korundu. Benzersiz araç sayımı, nesne kimlikleri ve takip sonraki parçada eklenecek.
- Parça 3 tamamlandı. Genel proje ilerlemesi yaklaşık **%35** (Parça 0 %5 + Parça 1'in yarısı %5 + Parça 2 %10 + Parça 3 %15).

## Çalışma kuralları

1. Her işi küçük ve anlaşılır parçalara böleceğiz.
2. Bir parça tamamlanınca bu günlüğe ne yaptığımızı ve yeni ilerleme yüzdesini ekleyeceğiz.
3. Herhangi bir yazılım kurmadan önce kurulu olup olmadığını kontrol edeceğiz.
4. Yeni bir kavram çıktığında önce ne işe yaradığını açıklayacağım, sonra adım adım uygulayacağız.

### 2026-11-27 — Gerçek trafik videosu seçildi ve takip adımı başlatıldı

- Kullanıcının yönlendirmesiyle bundan sonraki geliştirme ve denemelerde gerçek trafik videosu kullanma kararı alındı. Önceki yapay/durağan örnek artık kullanılmayacak.
- Tiago Silva'nın Zenodo'da yayımladığı *Dataset for Traffic Evaluation* kaydından `video3.mp4` indirildi. Dosya 1280 × 720, 30 FPS ve yaklaşık 8.4 saniye; boyutu yaklaşık 9.4 MB.
- Kare incelemesinde gerçek bir kavşak ve araç trafiği görüldü. Görüntüde kaynak içeriğin başlığı ve oynatıcı grafikleri de yer alıyor; bu sınırlama `data/README.md` içinde kaydedildi.
- Kaynak, yayınlayan, lisans beyanı, atıf bağlantısı ve indirme bilgisi `data/README.md` dosyasına eklendi. Büyük video dosyası Git'e eklenmesin diye `data/raw/*.mp4` `.gitignore` içine alındı.
- Kurulum kontrolünde ByteTrack yapılandırmasının mevcut Ultralytics paketinde zaten bulunduğu görüldü; yeni paket kurulmadı.
- Uygulama gerçek örneği doğrudan seçebilme ve bilgisayardan video yükleyebilme seçenekleri sunacak şekilde düzenlendi. Tam video işleme düğmesi ByteTrack ile takip kimliklerini videoya ekleyip sınıf bazında benzersiz takip kimliği sayısını raporlayacak şekilde değiştirildi.
- Şimdi bu gerçek videoda web uygulamasından takip çıktısını çalıştırıp kontrol edeceğiz. Bu kontrol ve sonuçlar doğrulanınca Parça 4 tamamlandı olarak işaretlenecek.
- Parça 4 başladı. Genel ilerleme önceki yaklaşık %35 seviyesinde; yeni takip alt adımı doğrulanana kadar yüzde artırılmadı.

### 2026-11-27 — Parça 1 ve Parça 4 tamamlandı: gerçek trafikte ByteTrack

- Gerçek kavşak videosu uygulamadaki varsayılan örnek olarak açıldı; kullanıcı isterse kendi videosunu da seçebiliyor. Ekranda 1280 × 720, 8 saniye ve 30 FPS bilgileri doğrulandı.
- Ultralytics'in yerleşik `bytetrack.yaml` takipçisi, `persist=True` ile ardışık karelerde çalıştırıldı. Yeni yazılım kurulmadı. Uygulama RTX 2050 üzerinde çalıştı.
- Web ekranındaki düğmeyle 251 karenin tamamı işlendi; kimlik etiketli MP4 üretildi ve indirme/önizleme alanları oluştu.
- Model kareler toplamında 2662 tespit kutusu buldu. Takip özetinde yaklaşık benzersiz kimlik sayıları: otomobil 63, motosiklet 2, yaya 18, kamyon 19. Bu, 102 tahmini takip kimliğidir; gerçek benzersiz araç sayımı olarak değerlendirilmemelidir.
- Video üzerinde kaynak oynatıcı yazıları bulunduğu ve model güveni bazı sınıflarda düşük olduğu için kimlikler hata/tekrar içerebilir. Bu örnekte etiketli gerçek takip doğrulaması bulunmadığından IDF1/HOTA ölçülmedi.
- Örnek kaynak/lisans ve görüntüdeki oynatıcı grafikleri `data/README.md` dosyasında açıklandı; video dosyası Git dışında tutuluyor.
- Parça 1'in veri kaynağı seçimi ve Parça 4'ün temel takip alt adımı tamamlandı. Sonraki parça takiplerden geçiş çizgisi sayımı, yön ve zamana göre yoğunluk çıkarmak olacak.
- Genel ilerleme yaklaşık **%55** (Parça 0 %5 + Parça 1 %10 + Parça 2 %10 + Parça 3 %15 + Parça 4 %15).

### 2026-11-27 — Parça 4 düzeltmesi: küçük ID etiketleri ve motosiklet+sürücü birleştirme

- Kullanıcının gerçek örnekte fark ettiği iki sorun incelendi: otomatik çizilen etiketler fazla büyük görünüyordu; YOLO `person` ile `motorcycle` sınıflarını ayrı kutular olarak çiziyordu.
- Ultralytics'in büyük varsayılan etiketleri yerine OpenCV ile daha ince kutular ve küçük, kısa sınıf/ID etiketleri çizildi (ör. `moto #12`). Gerçek videonun sonuç önizlemesinde etiketlerin küçüldüğü tarayıcıda kontrol edildi.
- Bir motosiklet kutusuyla yatay ve dikey olarak yakın/hizalı kişi kutusu eşleşirse kişi kutusu motosiklet kutusuyla birleştiriliyor; ayrı yaya nesnesi ve kişi ID'si olarak çizilmiyor/sayılmıyor. Böylece sürücünün yakındaki bağımsız yayalarla karışma ihtimalini azaltan geometrik koşullar eklendi. Bu, yeniden eğitilmiş bir model değil; konuma dayalı kestirimdir ve hatalı eşleşebilir.
- Gerçek video RTX 2050 üzerinde tekrar işlendi: **251 kare**, karelerde **2587** birleştirilmiş/normal nesne tespiti. Özet: motosiklet (sürücü dahil) **95** kare tespiti ve **2** takip kimliği; yaya **49** (önce 117 kişi kutusuydu; 68 kişi-kare eşleştirmesi motosikletle birleştirildi); otomobil **2077/64**, kamyon **366/19** (kare tespiti/takip kimliği).
- Bu sonuçlar etiket boyutunun azaltıldığını ve sürücü kutularının bu örnekte birleştirildiğini doğruluyor. IDF1/HOTA doğrulaması hâlâ yok; eşleştirme koşulları başka kamera açıları ve motosiklet konumlarıyla ayrıca gözden geçirilmeli.
- `README.md` ve arayüz açıklaması güncellendi. Genel ilerleme yaklaşık **%55** olarak kaldı; Parça 4'teki kullanılabilirlik düzeltmesi yeni bir ana parça sayılmadı.

### 2026-11-27 — Kullanıcı ekran görüntülerindeki çift ID ve arka yolcu sorunları

- Ekran görüntülerinde aynı araca neredeyse aynı yerde iki kutu çizildiği, kutuların farklı sınıf/ID taşıdığı görüldü. Bu, dedektörün aynı aracı hem otomobil hem kamyon gibi farklı sınıflarda çıkarabilmesiyle uyumlu.
- YOLO tespitinde sınıf-bağımsız NMS (`agnostic_nms=True`, IoU 0.85) açıldı. Çok yüksek oranda üst üste gelen farklı sınıf kutularından yalnızca daha güçlü olanı takipçiye aktarılır. Aynı karedeki kutu toplamı gerçek videoda **2587'den 2551'e** indi; çıktı yeni ayarla 251 karede tamamlandı.
- Motosiklet eşleştirmesinde bir motosiklete yalnızca tek kişi bağlanması şartı kaldırıldı. Geometrik koşula uyan sürücü ve arka yolcu artık aynı motosiklet kutusunda ve motosikletin takip ID'si altında birleştiriliyor; ayrı `yaya` kimliği olarak gösterilmiyor.
- Yeni örnek çalıştırma özeti: kamyon **328 tespit / 6 ID**, motosiklet (sürücü/yolcu dahil) **112 / 3**, otomobil **2072 / 71**, yaya **39 / 9**. Değerler kare tespiti / yaklaşık benzersiz ID adedidir; etiketli referans verisi olmadığı için kesin araç sayımı ya da IDF1/HOTA değildir.
- Sınıf-bağımsız filtre çok yakın iki ayrı aracı da yanlışlıkla bastırabilir. Bu sınır arayüzde ve README'de açıklandı. Kurulum yapılmadı.
- Güncel analiz tarayıcıda gerçek trafik videosuyla tamamlandı; proje ilerlemesi yaklaşık **%55** olarak kaldı.

### 2026-11-27 — Kullanıcının gönderdiği MP4'ü inceleme ve düzeltmeyi yeniden ele alma

- Kullanıcının indirdiği MP4 kare kare incelendi. Aynı araç üzerinde farklı sınıf kutularının/ID'lerinin birlikte göründüğü doğrulandı; önceki yanıtım kutu adedindeki düşüşü hatalı biçimde çözümün yeterli kanıtı gibi sundu. Bu değerlendirme doğru değildi.
- Nedenlerden biri önceki IoU eşiğinin 0.85 olmasıydı. Örtüşme bu eşiğin altında kaldığında iki kutu da geçiyordu. Sınıf-bağımsız NMS eşiği 0.50'ye indirildi.
- Kodda `persist=True` tek video içindeki kareler için gereksizdi ve `st.cache_resource` ile saklanan modelin tracker durumunu yeni analizlere taşıyabiliyordu. Yeni analizlerde tracker temiz başlayacak şekilde `persist=False` yapıldı; tek dosya videosunun ardışık karelerinde takip durumu korunur.
- Motosiklet eşleştirmesinde bir motosiklete birden fazla hizalı kişi bağlama iyileştirmesi korundu; bu sürücü ile arka yolcunun aynı motosiklet kutusu/ID'si altında görünmesini hedefliyor.
- Kullanıcının gönderdiği MP4 önceki ayarlarla üretilmiş olduğu için yeni ayarların kanıtı sayılmayacak. Yeni MP4, gerçek kaynak video yeniden işlenip çıktının gözle kontrol edilmesiyle doğrulanacak.

### 2026-11-27 — Son MP4 çıktısı yeniden incelendi ve sınıf/ID gösterimi düzeltildi

- Yeni ayarlarla oluşturulan gerçek örnek MP4'ü (1280 × 720, 8.37 saniye) doğrudan açıp 0. ve 6. saniye karelerini karşılaştırdım. Mor SUV iki karede de aynı `#7` kimliğini taşıyor; ancak önceki videoda etiketi ilk karede `oto`, ileride `kamyon` olarak değişiyordu. İkinci karede motosiklet ve iki kişi aynı `moto` kutusunda; yolcular ayrıca yaya kutusu/ID'si olarak görünmüyor.
- İlk sınıf oylaması yalnızca o ana kadarki kareleri kullandığı için bir ID'nin erken kare etiketi sonradan değişebiliyordu. Akışı iki geçişe ayırdım: önce videodaki sınıf güven oyları ve takipler toplanıyor, sonra çıktı video baştan çiziliyor. Böylece her takip ID'si çıktı boyunca tek çoğunluk sınıfıyla etiketleniyor.
- Motosikletle birleştirilip görünmeyen `person` takipleri ByteTrack'in iç numara sayacını artırıyordu. Ekranda kalan tespitlere ayrı, ardışık gösterim ID'leri veriliyor. Güncel çıktının ilk ve 6. saniye karelerinde SUV `kamyon #7` olarak tutarlı; motosiklet grubu `moto #30` olarak iki yolcuyu kapsıyor. Kutuların içinde aynı araca ait çakışan çift kutu bu iki kontrol karesinde görülmedi.
- Güncel çalıştırma web uygulamasında RTX 2050 ile tamamlandı: 251 kare, 2405 karelik tespit. Özet tablosu kare tespiti / görünen benzersiz ID olarak: kamyon **472 / 3**, motosiklet **95 / 2**, otomobil **1804 / 41**, yaya **34 / 9**. Bu örnek için etiketli gerçek takip doğrulaması olmadığı için IDF1/HOTA ve tespit doğruluğu hâlâ ölçülmedi; iki kare kontrolü videonun tamamının hatasız olduğunu kanıtlamaz.
- `README.md` ve arayüzde iki geçişli sınıf kararlılığı ile ardışık görünen ID'ler açıklandı. `.venv/bin/python -m py_compile app.py` başarılı oldu. Ek yazılım kurulmadı.
- Bu, Parça 4 içindeki takip çıktısı düzeltmesidir; genel proje ilerlemesi yaklaşık **%55** olarak kaldı. Bir sonraki ana adım geçiş çizgisi, yön ve zamana göre trafik akışı/yoğunluk analizidir.

### 2026-11-27 — Motosiklet yolcusu eşleştirmesi ve uzaktaki yayalar

- Kullanıcının bildirdiği iki sorun için önce gerçek video çıktısı ve `prepare_display_detections()` koşulları incelendi. Eski yolcu eşleştirmesi kişi kutusunun motosiklet kutusuyla belirgin biçimde kesişmesini beklediğinden, yalnızca motosikletin üzerinde oturan kişi kutularını kaçırabiliyordu.
- Eşleştirme yatay merkez yakınlığı ve dikey bağlantı aralığını da kullanacak şekilde genişletildi. Eşleşmeler küçük kişi kutusu filtresinden önce yapılıyor; eşleşen sürücü/yolcu ayrı `yaya` olarak çizilmiyor ve motosiklet kutusuna katılıyor.
- Uzaktaki bağımsız kişiler için görüntü yüksekliğinin %5’inden (en az 28 piksel) kısa kutular gizleniyor. Ayrıca yüksekliği görüntünün %10’undan kısa ve güven puanı %45’ten düşük kişi tespitleri de uzaktaki belirsiz sonuç kabul edilip gösterilmiyor. Böylece yakın ve büyük yaya tespitlerine aynı güven eşiği uygulanmıyor.
- Gerçek trafik örneği web uygulamasında RTX 2050 ile tekrar analiz edildi: 251 kare. Yaya tespitleri **34’ten 10’a**, yaya kimlikleri **9’dan 5’e** düştü; tüm sınıflardaki kare tespitleri toplamı **2405’ten 2381’e** indi. Motosiklet **95 kare / 2 ID** kaldı. Bu örnekte önceki güncel çıktı karesinde iki motosiklet yolcusu aynı moto kutusunda görünüyordu; yeni eşleştirme değişikliği bunu koruyor, fakat son MP4’ün indirilip görsel tekrar kontrolü tarayıcı bağlantısı zaman aşımı nedeniyle tamamlanamadı.
- README ve web arayüzü açıklaması yeni eşleştirme ve uzak kişi eşiklerine göre güncellendi. `.venv/bin/python -m py_compile app.py` başarılı; ek yazılım kurulmadı.
- Eşikler uzak/ufak gerçek yayaları da gizleyebilir; kamera açısı ve çözünürlüğe göre daha sonra ayarlanabilir. Proje ilerlemesi yaklaşık **%55** olarak kaldı.

### 2026-11-27 — Motosiklet tespitinin kareler arasında kaybolması düzeltildi

- Kullanıcının yeni MP4'ünde ve ekran görüntülerinde aynı kişiler bazı anlarda `yaya`, komşu anlarda motosiklet sürücüsü/yolcusu olarak görünüyordu. Görsel kanıt, motosiklet dedektörünün her karede nesneyi bulmadığını gösterdi; yalnızca aynı karedeki kutuları eşleştirmek bu boşlukları gideremiyordu.
- Videonun tüm kareleri toplandıktan sonra, kişi kutuları önceki/sonraki 30 karedeki (30 FPS'te 1 saniye) motosiklet kutularıyla konum ve dikey yakınlık üzerinden eşleştiriliyor. Eşleşen kareye aynı motosiklet takip ID'siyle geçici motosiklet kutusu ekleniyor; kişi ayrı yaya olarak kaldırılıyor. Kare aralığı kadar kutu konumunda küçük gecikme/yanlış eşleşme riski vardır.
- Gerçek örnek web uygulamasında tekrar işlendi (RTX 2050, 251 kare). Zamansal eşleştirme öncesi son özet olan **95 moto / 10 yaya** tespiti, güncel sürümde **104 moto / 1 yaya** tespitine dönüştü. Yaya ID'si **5'ten 1'e** indi. Toplam tespit 2381 kaldı; eşleşen kişi kutusu motosiklet tespitine dönüştüğü için toplam değişmiyor.
- Sonuç videosunun 4. saniye karesi tarayıcıda görsel olarak kontrol edildi: motosiklet üzerindeki kişiler `moto #29` kutusu içindeydi, ayrı yaya etiketi görünmüyordu. Geriye kalan tek yaya tespitinin başka karedeki motosikletle eşleşmeyen bir kişi olduğu henüz kare kare incelenmedi; bu nedenle mutlak çözüm iddiasında bulunmuyorum.
- Zamansal eşleştirme, 24 kare aralıklı sentetik örnekle ayrıca kontrol edildi; kişi `yaya` olarak kalmadı ve aynı motosiklet ID'si ara kareye taşındı. `.venv/bin/python -m py_compile app.py` başarılı. Kurulum yapılmadı.
- `app.py`, `README.md` ve bu günlük güncellendi. Genel proje ilerlemesi yaklaşık **%55** olarak kaldı.

### 2026-11-27 — Sürücünün kadraja ilk girişindeki yaya etiketi

- Kullanıcının son ekran görüntüsünde sürücü kadraja girdiği anda `yaya` etiketi alıyor, motosiklet kutusu ancak daha sonraki karelerde ortaya çıkıyordu. 1 saniyelik geriye dönük ilişkilendirme bu başlangıç gecikmesini karşılamıyordu.
- Zamansal eşleştirme aralığı 75 kareye (30 FPS'te 2,5 saniye) çıkarıldı. Sonradan görülen motosiklet izinin ilk birkaç kutusundan hareket yönü/hızı hesaplanıyor; ilk moto tespitinden önceki uyumlu sürücü kutuları tahmin edilen moto konumuna bağlanıp aynı moto ID'siyle çiziliyor.
- Gerçek örnek video RTX 2050 ile yeniden işlendi: **251 kare**. Sonuç özetinde artık Yaya satırı kalmadı; motosiklet **105 kare / 2 ID**. Bir önceki sürümde **Yaya 1 / 1 ID**, motosiklet **104 / 2 ID** idi. Toplam tespit 2381 olarak kaldı; ilk girişteki kişi kutusu motosiklet kutusuna dönüştürüldü.
- Çıktının yaklaşık 2. saniyesinde ilk giriş bölgesi tarayıcıda kontrol edildi; ayrı yaya etiketi görünmedi. Geriye dönük kutu tahmini gerçek aracın hareketinden sapabilir ve yakın bir yayayı yanlış eşleştirebilir; bu yüzden 2,5 saniyelik pencere ve moto izinin hareketiyle sınırlandırıldı.
- Başlangıçtan 20 kare önceki yolcu için sentetik hareket testi başarılı oldu; `.venv/bin/python -m py_compile app.py` başarılı. Ek paket kurulmadı.
- Arayüz açıklaması, `README.md` ve bu günlük güncellendi. Genel ilerleme yaklaşık **%55** olarak kaldı.


### 2026-11-27 — Yeni trafik videosu ve temel geçiş sayımı

- Kullanıcının isteğiyle yeni bir gerçek trafik videosuna geçildi. İndirilenler klasöründeki 1920 × 1080, yaklaşık 29.97 FPS ve 31.3 saniyelik yoğun kavşak videosu `data/raw/traffic_video4.mp4` olarak projeye alındı. Önceki kısa örnek de arayüzde seçenek olarak korundu.
- Video dosya adının Pexels video kimliği biçimine benzemesine rağmen özgün yayın sayfası/üreticisi doğrulanamadı. Bu nedenle `data/README.md` lisans bilgisini açıkça doğrulanmamış olarak işaretliyor.
- Takip çıktısı için ekrandan yüzde konumu ayarlanabilen yatay sanal sayım çizgisi eklendi. Takip edilen bir nesnenin merkezi çizgiyi ilk geçtiğinde bir geçiş sayılıyor; yukarıdan aşağı ve aşağıdan yukarı yönler, sınıflar bazında tabloda gösteriliyor. Çizgi çıktı MP4'üne de çiziliyor.
- Parça 5'in ilk alt adımı uygulandı. Bu temel sayım tek çizgi ve sabit kamera varsayar; tam alan yoğunluğu/zaman dilimi raporu ve yanlış sayımların etiketli veriyle ölçümü henüz yok.
- Yeni video web arayüzünde RTX 2050 ile işlendi: **938 kare** tamamlandı, karelerde toplam **14.551** nesne tespiti. Takip özeti: otomobil 177 ID, kamyon 24, otobüs 7, motosiklet 1 ve yaya 3. Bu rakamlar tespit/ID özetidir; yer gerçeği sayımı değildir.
- %55 çizgi konumunda gerçek videoda **4 geçiş** raporlandı: yukarıdan aşağı 2 kamyon ve 1 otomobil; aşağıdan yukarı 1 otobüs. Çizgi videoya çizildi ve yön tablosu arayüzde göründü. Kamera açısında yatay hareketlerin çizgiyi geçmemesi sayıyı düşük tutabilir; çizgi konumunu kullanıcı değiştirebilir. Bu yüzden sonuç temel işlevin çalıştığını gösterir, sayım doğruluğunu kanıtlamaz.
- `app.py` derleme kontrolü ve `git diff --check` başarılı oldu. Ek paket kurulmadı. Yaklaşık ilerleme **%58**: Parça 5'in ilk temel alt adımı gerçek videoda çalıştırıldı; yoğunluk/zaman raporu ve sayım kalibrasyonu sonraki iş.


### 2026-11-27 — Kullanıcının tespit sorunları ve şeritlere göre çizgi sayımı

- Önceki analiz videosundaki şikâyetler çıktının sayım özeti ve kaynak videonun 7., 10. ve 15. saniye civarındaki görüntüleri karşılaştırılarak incelendi. 640 piksel giriş boyutunda motosikletin güveni %18 kaldığı için %25 tespit eşiğini geçemedi. 1080p görüntüdeki sol yaya ise 54 piksel altı kişi kutularını silen %5 yüksekli filtresine takılabiliyordu.
- Kısa kare karşılaştırmasında 960 giriş boyutunda motosiklet %44, sol yaya %12 güvenle bulundu. Uygulamanın giriş boyutu 640'tan 960'a çıkarıldı, tespit güven eşiği %25'ten %10'a indirildi. Kişi kutusu alt sınırı 54 pikselden en az 18 piksele (%1,5) düşürüldü; çok küçük kutular için zayıf güven filtresi korundu. Bu, küçük/uzak araçlarda ve yayalarda yakalama ihtimalini artırır, fakat yanlış kutu ihtimalini de artırabilir.
- Yeni çalıştırma RTX 2050 üzerinde 938 karenin tamamında bitti. Kare tespit sayısı **14.551'den 29.161'e** yükseldi. Özet: otomobil **25.714 kare / 226 ID**, kamyon **2.181 / 18**, otobüs **956 / 3**, motosiklet **30 / 1**, yaya **280 / 7** (kare tespiti / takip kimliği). Bu değerler etiketli referans verisi olmadan doğruluk metriği değildir.
- Üretilen MP4'ün 7. saniyesinde sol kenardaki yürüyen kişi `yaya #51` olarak, 10. saniyesinde sağ şeritteki motosiklet ve sürücüsü `moto #94` olarak tek moto kutusunda görüldü. İncelenen karelerde çevredeki otomobillerin önceki çalıştırmaya kıyasla daha fazla kısmı kutulanmıştı. Her karede yakalama ve tüm video için kimlik doğruluğu garanti edilmedi; IDF1/HOTA hesaplanmadı.
- Yatay sayım çizgisi orta ayırıcı etrafında iki segmente bölündü. Orta ayırıcı konumu arayüzde ayarlanabiliyor (bu video için varsayılan %45); sonuç tablosu sol/sağ şerit, yön ve sınıfı ayrı gösteriyor. Yeni çalıştırmada **12 geçiş** raporlandı: sağ şeritte yukarıdan aşağı 4 (3 otomobil, 1 kamyon); sol şeritte yukarıdan aşağı 6 (4 otomobil, 2 kamyon), aşağıdan yukarı 2 (1 otomobil, 1 otobüs).
- Sayım çizgisi bu videoda yaklaşık %55 yükseklikte yataydır; şerit etiketi orta ayırıcıya göre belirlenir. Takip/tespit hataları sayıyı değiştirebilir; bu nedenle sonuç yaklaşık akış göstergesidir.
- Ek yazılım kurulmadı. Derleme kontrolü ve `git diff --check` başarılı; tarayıcıda yeni MP4 gözle incelendi. Genel ilerleme yaklaşık **%58**; Parça 5'in ilk sayım alt adımı sürüyor.

### 2026-11-28 — Kapanan yaya izi, düşük güven kutuları ve video çıktısı incelemesi

- Kullanıcının gönderdiği ekran görüntüleri incelendi. Sonuçta motosiklet sürücüsünün `yaya` görünmesi, yayanın yürürken kaybolması, bazı araçların kaçması ve sayım çizgisinin yukarıda kalması ayrı sorunlar olarak ele alındı.
- Gerçek örnek videonun 8–16. saniyeleri ham karelerde incelendi. Yol kenarındaki yaya araçların arkasında 11–14. saniyelerde kısmen kapanıyor; YOLO26s bazı karelerde kişiyi yalnızca %1–9 güvenle buluyor, ByteTrack de bu zayıf karelerdeki izi sürekli kimliğe çeviremiyordu.
- Tam video takibinde düşük güvenli aday sınırı %5'ten %1'e indirildi; ByteTrack'in düşük eşik değeri de %1 yapıldı. %5 altındaki kutular ekranda doğrudan serbest bırakılmıyor: farklı iki kararlı yaya izini en az iki ara kare aynı hareket doğrusu üzerinde desteklerse ID birleştiriliyor ve eksik ara kareler kutu olarak tamamlanıyor. Sentetik 5 karelik örnekte birleştirme ve ID sürekliliği doğrulandı.
- Sayım çizgisi varsayılanı %65'ten %72'ye indirildi. Sol ve sağ çizgi bölümlerinin turkuaz/mor renkleri mevcut çizim koduyla birlikte web çıktısında tekrar doğrulandı.
- Güncel kodla 1920 × 1080, 31 saniyelik video web uygulamasında RTX 2050 üzerinde yeniden işlendi: 938 kare ve **40.884** kare tespiti. Özet: motosiklet **348 kare / 8 ID**, yaya **838 / 14 ID**, otomobil **33.204 / 259 ID**, kamyon **5.321 / 45 ID**, otobüs **1.173 / 3 ID**. Sonuç videosu tarayıcıda açılıp 10., 12. ve 17. saniye civarında gözle incelendi; kontrol edilen motosiklet sürücüsü `moto` kutusunun içinde kaldı, ayrı `yaya` etiketi görünmedi. Sayım çizgisi de aşağıdaydı ve iki rengi ayrıydı.
- Bu düzeltmeler yaya kopmasını azaltmayı hedefliyor; yaya/motosiklet kimliklerinin tüm 31 saniye boyunca kesintisiz olduğu veya tüm park araçlarının yakalandığı kanıtlanmış değil. Özellikle motosikletlerde 8 ID görülmesi kimlik parçalanmasının hâlâ incelenmesi gerektiğini gösteriyor. Etiketli yer-gerçeği verisi olmadan bu sayılar doğruluk metriği sayılmaz.
- Mevcut `.venv`, YOLO26s ağırlığı ve GPU kullanıldı; hiçbir Python paketi veya sistem yazılımı kurulmadı. `app.py` derleme kontrolü, birleştirme fonksiyonunun sentetik süreklilik kontrolü ve `git diff --check` başarılı oldu. Genel ilerleme **%58** olarak kaldı; bu iş Parça 4'ün iyileştirme adımıdır, yeni ana parça tamamlanmış değildir.

### 2026-11-28 — Parça 5: Zaman aralıklı trafik yoğunluğu

- Geçiş çizgisi sayımına ek olarak, video zamanını seçilebilir 10 saniye, 30 saniye, 1 dakika, 5 dakika, 15 dakika veya 1 saatlik aralıklara bölen yoğunluk özeti eklendi.
- Yoğunluk, her aralıkta kare başına ortalama görülen takipli otomobil, kamyon, otobüs ve motosiklet sayısı olarak hesaplanıyor. Sınıflar ayrı çizgilerle grafikte; ortalama değerler tablo ve genel özet metriğinde gösteriliyor. Bu değer araç geçiş adedi ya da doğruluk ölçümü değildir; görüntüdeki tahmini eş zamanlı trafik miktarını ifade eder.
- Gerçek 31 saniyelik video, varsayılan 10 saniyelik aralıkla web uygulamasında RTX 2050 üzerinde işlendi. **938 kare** tamamlandı; grafikte 00:00–00:10 için **39,25**, 00:10–00:20 için **42,59**, 00:20–00:30 için **45,95**, 00:30–00:31 için **44,97 araç/kare** gösterildi. Video genel ortalaması **42,69 araç/kare** oldu. Grafik ve tablo tarayıcıda görünür biçimde kontrol edildi.
- Yoğunluk aralığı mevcut video süresine göre kullanıcı tarafından seçilir; kısa örnekte saatlik eğilim iddiası üretilmez. Saatlik verilerde 1 saatlik aralık seçilebilir. Kaynak videoda gerçek saat damgası olmadığından gruplar video başlangıcından itibaren geçen süreyi gösterir.
- `README.md` ve bu günlük güncellendi. Var olan `.venv` ve Streamlit/Pandas kullanıldı; paket kurulmadı. Kod derleme kontrolü başarılı. Parça 5 artık çizgi geçişi ve yoğunluk alt adımlarını içeriyor; toplam proje ilerlemesi yaklaşık **%61** olarak güncellendi. Sıradaki küçük adım, risk puanına geçmeden önce şerit bazında yoğunluk raporunu eklemek.

### 2026-11-28 — Parça 5: Sol/sağ taraf yoğunluk raporu

- Zaman aralıklı yoğunluk raporuna ikinci grafik ve tablo eklendi. Her karedeki takipli araçlar, ayarlanabilir dikey ayırıcının solunda veya sağında olmalarına göre gruplandırılıyor; her aralık için kare başına ortalama araç sayısı hesaplanıyor.
- Bu sonuç gerçek yol şeridi geometrisini otomatik bulmuyor. Ayırıcıyı kullanıcının yolun ortasındaki refüje hizalaması gerekiyor; perspektifli görüntülerde x-koordinatına göre sol/sağ sınıflandırmasının yaklaşık olduğu arayüzde açıklandı.
- Mevcut `.venv` ve önceden indirilmiş YOLO ağırlıkları kullanıldı; bilgisayara paket kurulmadı. Yerel web uygulamasında gerçek 1920 × 1080, 31 saniyelik trafik videosu RTX 2050 üzerinde tekrar analiz edildi: **938 kare** tamamlandı, toplam kare tespiti **40.884** oldu. Sol/sağ grafik ve tablo tarayıcıda doğrulandı.
- 10 saniyelik aralıklar için sol/sağ ortalamaları sırasıyla **27,49 / 11,76**, **26,20 / 16,39**, **28,59 / 17,36** ve **26,11 / 18,87 araç/kare** çıktı. İki tarafın toplamı önceki sınıf grafiğindeki **39,25**, **42,59**, **45,95** ve **44,97** değerleriyle eşleşti.
- README ve proje günlüğü güncellendi. Parça 5, temel sayım ve yoğunluk dilimleriyle genişletildi; yaklaşık toplam ilerleme **%63**. Bir sonraki küçük parça risk puanlamasının girdileri olan takipli konum/hız bilgisini incelemek olacak; tehlike etiketleri olmadan sonuç doğruluk metriği sayılmayacak.

### 2026-11-28 — Parça 4: Düşük güvenli ve sınıfı kararsız izleri süzme

- Kullanıcının ekran görüntüsünde yol kenarındaki küçük bir nesnenin kısa süre `moto`, sonra `yaya` görünmesi incelendi. Tam video analizinde kutuların sonradan sınıf oylamasıyla sabitlendiği, fakat ekrana düşük güvenli küçük adayların da girebildiği görüldü.
- Takip için düşük güvenli adaylar korunuyor; sonuç videosunda büyük kutular için en az **%15**, 110 pikselden küçük nesneler için **%30** güven aranıyor. Küçük iz en az 3 karede görülüp ortalama güveni **%25** olursa kare başına eşik **%12**'ye düşüyor.
- Aynı takip izi motosiklet ve yaya arasında iki sınıfta birbirine yakın kanıt verirse (baskın sınıfın oy payı **%72'nin altındaysa**) bu iz gizleniyor. Diğer izlerde tek bir baskın sınıf tüm video karelerinde kullanılıyor; böylece aynı ID'nin sonradan etiket değiştirmesi engelleniyor.
- Gerçek 31 saniyelik video web uygulamasında RTX 2050 ile yeniden işlendi: **938 kare**, **39.376** gösterilen kare tespiti. Önceki sonuçtaki 40.884'e göre toplam tespit yaklaşık **%3,7** azaldı. Motosiklet **180 kare / 7 ID**, yaya **744 kare / 14 ID** oldu (önceki: 348 / 8 ve 838 / 14). Bu azalma seçicilik artışını gösteriyor; tek başına doğruluk kanıtı değil.
- Ekran görüntüsündeki `yaya #120` izini yeni çalıştırmadaki bir ID'ye kesin eşleştiremedim; ID'ler her analizde yeniden veriliyor. Bu nedenle yeni eşiklerin bu özel kişiyi doğru sınıfta gösterdiğini kesinleştirmiyorum. Yeni sonuç videosu uygulamada hazır; sonraki gözden geçirme bu sağ üst bölgeyi özellikle kontrol etmeli.
- Mevcut `.venv` kullanıldı, paket kurulmadı. `app.py` derleme kontrolü ve canlı web analizinde sol/sağ yoğunluk dahil sonuç üretimi başarılı oldu. Bu Parça 4'te bir iyileştirme; genel ilerleme yaklaşık **%63** olarak kaldı.

### 2026-11-28 — Sağ üstteki uzaktaki kişi/motosiklet izine daha sıkı güven filtresi

- Kullanıcının önceki analiz çıktısındaki sorunlu sahne gerçek sonuç videosunda 8–11. saniyelerde yeniden incelendi. Eski çıktıda 9. saniyede kısa bir `yaya` etiketi, 10. saniyede ise yakın bölgede `moto` etiketi görülüyordu; bu, düşük çözünürlükteki geçici sınıf karışıklığıyla uyumluydu.
- 110 pikselden küçük kişi kutuları için gösterim koşulu sıkılaştırıldı: bir iz en az 3 karede ortalama %50 güvene ulaşmalı (bu izde kare başına %30); bu tutarlılık yoksa yalnızca %65 veya üstü tekil tespit gösterilir. Küçük araçların mevcut eşikleri korunuyor.
- Güncel gerçek trafik videosu uygulamada RTX 2050 ile yeniden işlendi: **938 kare**. Yeni özette yaya tespitleri **744’ten 247’ye**, yaya takip kimliği **14’ten 5’e** düştü; motosiklet **180 kare / 7 ID** olarak kaldı. Toplam kare tespiti 39.376’dan **38.879’a** indi. Bu, daha seçici gösterimi kanıtlar; uzaktaki gerçek yayaların bir kısmı da saklanabilir.
- Yeni etiketli MP4 tarayıcıda 8., 9., 10. ve 11. saniyelerde açıldı. Önceki çıktıda 9. saniyede görülen geçici yaya etiketi yeni videoda yok; 10. ve 11. saniyelerde ilgili sağ bölgedeki küçük nesne `moto` etiketiyle görünüyor. Ekrandaki motosiklet ID'si iki seçili kare arasında değişti; bu yüzden sınıf görünümünün tutarlılığı düzelse de ID sürekliliğinin tamamen çözüldüğünü iddia etmiyorum. Ekran görüntüsündeki eski `#120` kimliğini yeni analizde kesin eşleştiremiyoruz; ID'ler her analizde yeniden veriliyor.
- README ve arayüz açıklaması yeni eşikleri anlatacak şekilde güncellendi. `.venv` kullanıldı; yeni yazılım kurulmadı. `py_compile` ve `git diff --check` başarılı. Bu Parça 4'te hedefli bir iyileştirme; genel ilerleme yaklaşık **%63** olarak kaldı.

### 2026-11-29 — Parça 5: Risk puanına hazırlık için takip hareketi

- Planlanan sonraki küçük adım kapsamında her takip kimliğinin kareler arasındaki merkez konumundan görüntü içi hareket yönü ve yaklaşık hız özeti çıkarıldı. En fazla 0,5 saniye aralıklı ardışık gözlemlerden yatay/dikey piksel hızı hesaplanıyor; kutu titremesini azaltmak için iz başına medyan kullanılıyor.
- Web arayüzüne uzun süre izlenen 30 nesne için takip ID'si, sınıf, iz süresi, görülen kare sayısı, görüntü yönü ve piksel/sn tablosu eklendi. Açıklamada bunun km/sa olmadığını ve tek başına risk/tehlike tespiti sayılmadığını belirttik; sabit kamera perspektif kalibrasyonu henüz yok.
- Gerçek 1920 × 1080, 31 saniyelik video `.venv` içindeki mevcut YOLO modeli ve RTX 2050 ile tekrar işlendi: **938 kare** tamamlandı. Tarayıcıda hareket tablosu görsel olarak doğrulandı; örnek olarak kamyon ID 34 için **38,9 piksel/sn**, 29,8 saniyelik iz ve 876 görülen kare raporlandı.
- `README.md` bu sınırlamayı ve hareket özetini açıklar. Ek yazılım kurulmadı. Bu adım risk puanının giriş özelliklerini hazırlıyor; tehlikeli yakınlaşma kararı ve doğruluk ölçümü sonraki küçük parçadır. Genel ilerleme yaklaşık **%63** olarak kaldı.

### 2026-11-29 — Parça 5: Yakınlaşma riski için ilk görüntü düzlemi puanı

- Hareket özetinden sonra aynı karede birlikte izlenen nesne çiftleri için göreli konum/hız kullanılarak en fazla 3 saniye içindeki görüntü düzlemi en yakınlaşma zamanı tahmin edildi. Yakınlık kutu yüksekliklerinin toplamına göre normalize edildi; yaklaşma zamanı ve beklenen aralık birleştirilerek 0–100 arası sezgisel puan üretildi. Aynı takip çifti için videodaki en yüksek puan tutuluyor, arayüzde en yüksek 20 çift gösteriliyor.
- Gerçek 31 saniyelik video RTX 2050 ile 938 kare işlendi; arayüzde aday tablosu ve özet sayacı doğrulandı. İlk 20 kayıt içinde en yüksek görülen puan 84 oldu (örnek kayıtlar 10,4 sn ve 27,9 sn). Bu, olasılık yüzdesi değildir; sabit kamera kalibrasyonu veya tehlike etiketiyle doğrulanmış gerçek kaza/near-miss sayısı olarak yorumlanamaz. Mevcut video üzerinde adayların elle etiketlenmesi ve eşiklerin precision/recall/F1 ile değerlendirilmesi hâlâ yapılmadı.
- Arayüzde sayaç “Listelenen aday (en fazla 20)” olarak açıklandı; README puanın ne ifade ettiğini ve sınırlarını anlatıyor. Mevcut `.venv`/YOLO/GPU kullanıldı, kurulum yapılmadı. `.venv/bin/python -m py_compile app.py` ve `git diff --check` başarılı oldu.

### 2026-11-29 — Risk adaylarını görsel gözden geçirme

- Risk tablosunda öne çıkan 5,1; 9,1; 10,4; 14,1; 27,9 ve 31,2 saniyelerdeki kaynak video kareleri incelendi. Kareler yoğun trafik gösteriyor; ancak kutulu analiz çıktısı bu oturumda kayıtlı olmadığı için görüntüdeki araç çiftlerini takip ID'leriyle eşleştirip olayın gerçekten tehlikeli olup olmadığını doğrulamak mümkün olmadı.
- Bu nedenle risk puanının doğrulandığı veya eşiklerin ayarlandığı sonucu çıkarılmadı. Gerçek doğrulama için sonraki adım: uygulamada videoyu yeniden analiz edip aday zamanlarını kutulu çıktı üzerinde incelemek ve küçük bir elle etiketlenmiş değerlendirme listesi oluşturmak. Yalnızca risk adaylarını etiketlemek precision için örnek sağlar; recall ölçmek için risk adayı olmayan zamanlarda da yer-gerçeği etiketleri gerekir.
- Yerel web uygulaması `127.0.0.1:8501` üzerinde yeniden başlatıldı ve tarayıcıda açıldığı kontrol edildi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%65** olarak kaldı; bu inceleme doğrulama ihtiyacını netleştirdi, risk modelini tamamlamadı.

### 2026-11-29 — Risk adayını kutulu videoda açma

- Aday tablosuna seçim alanı eklendi. Seçilen risk satırındaki zaman, nesne çiftleri ve puan birlikte gösteriliyor; altındaki kutulu video oynatıcı aday zamanından yaklaşık 1 saniye önce başlıyor. Böylece kullanıcı risk puanının hangi sahneye karşılık geldiğini doğrudan uygulamada inceleyebilir.
- Bu özellik adayları elle gözden geçirmeyi kolaylaştırır; tehlike etiketi girmez ve precision/recall/F1 üretmez. Genel ilerleme yaklaşık **%65** olarak kaldı. Yeni paket kurulmadı.
- Güncel örnek video RTX 2050 ile yeniden işlendi: **938 kare**, 20 risk adayı. Tarayıcıda 10,4 saniyelik adaydan 27,9 saniyelik adaya geçildi; seçici metninin ve önizleme açıklamasının yeni zamanı gösterdiği doğrulandı. `py_compile` ve `git diff --check` başarılı oldu.

### 2026-11-29 — Risk adaylarını elle etiketleme

- Seçilen aday için “tehlikeli yakınlaşma”, “tehlikeli değil” ve “belirsiz” etiketleri eklendi. Etiketler aynı tarayıcı oturumunda saklanıyor ve aday listesi CSV olarak indirilebiliyor; yeni video seçilince etiketler sıfırlanıyor.
- Arayüz, yalnızca net etiketlenmiş adaylarda kabul oranını gösteriyor. Bu oran tüm video için precision değildir; recall ve F1 de üretmez. Kullanım açıklaması README'ye eklendi.
- Ek yazılım kurulmadı. Genel ilerleme yaklaşık **%66**: risk inceleme/veri toplama aracı eklendi; elle etiketleme, eşik ayarı ve yer-gerçeğiyle metrik hesabı hâlâ yapılmalı.

### 2026-11-29 — Risk etiketlerini kalıcı saklama

- Elle verilen aday etiketleri artık video dosyasının SHA-256 parmak izine göre `data/annotations/` altındaki JSON dosyasına yazılıyor. Aynı video seçildiğinde etiketler yeniden yükleniyor; yeni videoya geçince önceki videonun etiketleri karışmıyor.
- README kaydetme biçimini açıkladı. Bu iyileştirme değerlendirme verisini korumayı sağlıyor, risk skorunun doğruluğunu kanıtlamıyor. Yeni paket kurulmadı; genel ilerleme yaklaşık **%67**.

### 2026-11-29 — Risk incelemesi için kısa kutulu klip

- Tam videonun zaman çubuğunda aday zamanına gitmek tarayıcı oynatıcısında güvenilir görünmedi. İnceleme alanı artık adaydan yaklaşık 1 saniye önce başlayan bağımsız 4 saniyelik kutulu MP4 klip hazırlıyor. Aynı video ve aday için klip önbelleğe alınır; FFmpeg zaten mevcut olduğundan kurulum yapılmadı.
- Kod sözdizimi ve diff biçim kontrolleri başarılı. Bu, sahneye erişimi kolaylaştırır; risk puanını doğrulamaz. Genel ilerleme yaklaşık **%67** olarak kaldı.

### 2026-11-29 — Gereksinim kontrolü ve birleşik analiz raporu

- Proje hedefleri mevcut uygulamayla yeniden karşılaştırıldı. Video yükleme/web arayüzü, YOLO tespiti, ByteTrack takibi, çizgi geçiş sayımı, yön, zaman ve sol/sağ yoğunluk, hareket özeti ve sezgisel risk adayları mevcut. Risk adaylarını videodan inceleme ve elle etiketleme aracı da var.
- İlk kontrol anında eksikler açıkça kaydedildi: etiketli test kümesi ve mAP@50 yok; IDF1/HOTA yer-gerçeği verisi olmadığından hesaplanamıyor; risk precision/recall/F1 için yeterli pozitif/negatif etiket yok; YOLO–RT-DETR karşılaştırması yapılmadı; FPS ölçümü kaydedilmiyor. Saatlik yoğunluk yalnızca videonun kendi zaman aralıkları için raporlanabilir, gerçek saat damgası değildir. Sonraki alt adımda yalnızca üç karelik CPU pilotu yapıldı.
- Analiz tamamlandığında tüm sonuç tablolarını, video metadata'sını ve video bazlı risk etiketlerini bir araya getiren **indirilebilir JSON raporu** eklendi. Rapora ölçülmeyen başarı ölçütleri ve nedenleri de ekleniyor; mevcut yaklaşık risk puanı doğrulanmış olay gibi sunulmuyor.
- README, bu rapor içeriğini ve henüz yapılmamış YOLO–RT-DETR tam video karşılaştırmasını açıklıyor. Paket kurulumu yapılmadı. Bu teslim edilebilirlik alt adımıyla genel ilerleme yaklaşık **%68** oldu; metrikleri ölçmek ve model karşılaştırması yapmak sonraki ana işler.

### 2026-11-29 — RT-DETR desteği ve ilk model karşılaştırma pilotu

- Kurulum öncesi `.venv` kontrol edildi: Ultralytics **8.4.220**, `RTDETR` API'si ve YOLO ağırlığı hazırdı. RT-DETR ağırlığı önceden bulunmadı. Ultralytics'in resmi dokümanı `rtdetr-l.pt` modelini desteklenen önceden eğitilmiş dedektör olarak listeliyor; resmi ağırlık dosyası 63,4 MB olarak indirilip model başarıyla açıldı. Python paketi kurulmadı. Ağırlık `.gitignore` kapsamındadır, kaynak depoya eklenmez. Kaynak: [Ultralytics RT-DETR dokümantasyonu](https://docs.ultralytics.com/models/rtdetr).
- Aynı gerçek videonun 5., 15. ve 25. saniyelerinden üç kare, aynı 640 giriş boyutu, hedef sınıflar ve %25 güven eşiğiyle `YOLO26s` ve `RT-DETR-L` üzerinden geçirildi. Kısıtlı komut ortamında CUDA görünmediği için bu pilot CPU'da yapıldı; uygulamanın normal çalışma oturumunda RTX 2050 göründüğünü önceki tarayıcı analizleri göstermişti.
- Üç kare toplamındaki ham kutu adetleri: YOLO26s — yaya 1, otomobil 57, motosiklet 0, otobüs 3, kamyon 16; RT-DETR-L — yaya 8, otomobil 82, motosiklet 1, otobüs 4, kamyon 57. Pilot çağrı sürelerinden hesaplanan ortalama yaklaşık FPS CPU'da YOLO26s **2,77**, RT-DETR-L **4,14** oldu. Sadece kutu sayısı daha yüksek doğruluk demek değildir; sınıflandırma hataları, kaçırmalar ve yer-gerçeğiyle eşleşme bu üç karede ölçülmedi. CPU değerleri uygulamanın GPU FPS'i sayılamaz.
- Bu kısa deneme RT-DETR modelinin açıldığını ve çıkarım yaptığını doğruladı; YOLO–RT-DETR performans kıyaslamasını tamamlamadı. Tam video için karşılaştırma protokolü, sabit koşullar ve manuel/etiketli referans kareleri gerekiyor. mAP@50 hâlâ hesaplanmadı. Uygulamanın birleşik JSON raporu bu farkı doğru yansıtacak şekilde güncellendi.
- Genel ilerleme yaklaşık **%69**: karşılaştırma aşamasında yalnızca küçük pilot tamamlandı. Tespit doğruluğu için etiketli kareler, tam video hız ölçümü ve aynı referans etiketlerle iki modelin karşılaştırması sonraki iş.

### 2026-11-29 — GPU erişim sorununun kaynağı ve RTX 2050 doğrulaması

- Kullanıcı GPU'da çalışmayı engelleyen nedeni bulmamı istedi. Normal/kısıtlı komut ortamında `/dev/nvidia*` aygıtları yoktu; PyTorch CUDA 13.0 derlemli olmasına rağmen `torch.cuda.is_available()` False ve aygıt sayısı 0 görünüyordu. Bu, Python ortamı veya sistem sürücüsü arızası değildi; çalışma komutu GPU aygıtlarına erişemeyen sandbox içinde çalışıyordu.
- Salt okunur host kontrolünde NVIDIA **580.178.04** sürücüsü, CUDA **13.0** ve **RTX 2050** doğrulandı. Aynı proje `.venv` ortamında `torch.cuda.is_available()` True ve cihaz sayısı 1. `nvidia-smi` aynı anda çalışan proje Python sürecini GPU belleği kullanırken gösterdi.
- Kod incelendi: video analizinde `torch.cuda.is_available()` True ise `device=0` seçiliyor ve sonuçta NVIDIA cihaz adı gösteriliyor; CUDA erişimi yoksa CPU'ya dönüyor. Kaynak koda veya sürücüye düzeltme gerekmedi. Normal bilgisayar terminalinde başlatılan web uygulaması GPU kullanır; kısıtlı komut ortamındaki ad hoc kontroller GPU'yu göremeyebilir.
- Önceki üç karelik karşılaştırma aynı 5/15/25 saniye karelerinde, 640 piksel ve %25 eşikte artık RTX 2050'de tekrarlandı. Kutular aynı kaldı: YOLO26s **1 yaya / 57 otomobil / 0 motosiklet / 3 otobüs / 16 kamyon**; RT-DETR-L **8 / 82 / 1 / 4 / 57**. Bir ısınma çağrısından sonra üç karelik ölçülen ortalama hız YOLO26s için **77,71 FPS**, RT-DETR-L için **15,90 FPS** oldu. Bu küçük GPU inference ölçümüdür; tam video FPS'i veya doğruluk metriği değildir. mAP@50 ve model doğruluğu için etiketli kare gerekir.
- Hiçbir paket kurulmadı; uygulamanın otomatik cihaz seçimini değiştirmedim, çünkü mevcut kod RTX 2050'yi zaten seçiyor. `README.md` düzeltildi. Genel ilerleme yaklaşık **%69** kaldı: GPU sorunu ortam teşhisiyle kapandı, tam video ve yer-gerçeğiyle model karşılaştırması sıradaki adımdır.

### 2026-11-29 — RTX 2050 üzerinde tam video YOLO–RT-DETR çıkarım karşılaştırması

- GPU erişimi doğrulandıktan sonra aynı 1920×1080, 31 saniyelik `traffic_video4.mp4` üzerinde iki dedektör aynı koşullarla çalıştırıldı: 640 piksel giriş, %25 güven eşiği, COCO hedef sınıfları (yaya, otomobil, motosiklet, otobüs, kamyon), kare atlamadan 938 kare. Her model ayrı ayrı RTX 2050'ye gönderildi; zaman ölçümü video okuma/çıkarım akışını kapsıyor, Streamlit'teki takip, çizim ve H.264 kodlama adımlarını kapsamıyor.
- YOLO26s: **938 kare / 12,38 sn / 75,78 kare/sn**; ham sınıf kutusu toplamları: yaya **303**, otomobil **18.460**, motosiklet **45**, otobüs **1.068**, kamyon **4.667**.
- RT-DETR-L: **938 kare / 53,49 sn / 17,54 kare/sn**; ham sınıf kutusu toplamları: yaya **1.679**, otomobil **26.110**, motosiklet **725**, otobüs **1.917**, kamyon **17.517**.
- RT-DETR-L bu eşikte çok daha fazla kutu verdi, fakat bu daha doğru olduğu anlamına gelmez; yanlış pozitif/negatif sayısı yer-gerçeği kutularıyla ölçülmedi. Bu akış mAP@50, model doğruluğu veya uygulamanın uçtan uca FPS ölçümü değildir. Ön sonuç, bu videoda ve bu ayarlarda YOLO26s'nin dedektör akışında belirgin biçimde daha hızlı olduğudur; doğruluk kararı etiketli veri gelene kadar açık kalır.
- İki modelin tam video hız/ham tespit sonuçları README ve analiz raporunun ölçüm açıklamasına işlendi. Hiçbir Python paketi veya sürücü kurulmadı/değiştirilmedi. Ölçüm ve model karşılaştırma aşaması için genel ilerleme yaklaşık **%70** olarak güncellendi.

### 2026-11-29 — İlk elle etiketli otomobil/otobüs mAP pilotu

- Projede COCO8/BDD100K gibi etiketli yer-gerçeği örneği bulunmadığı doğrulandı. Mevcut video kalabalık olduğu için rastgele tam kareleri elle kutulamak yerine, 15 ve 28. saniyelerden dörtgenleri net iki küçük kesit seçildi. Her karede görünen otomobil/otobüsler elle kutulandı: toplam **2 kare, 4 otomobil, 2 otobüs**. Görüntüler kaynağın lisansı doğrulanmadığı için yerel tutuluyor ve Git dışında bırakılıyor; `scripts/prepare_evaluation_sample.py` kesitleri yerel videodan yeniden üretir.
- `scripts/evaluate_labeled_sample.py` eklendi. COCO sınıf ID'lerini yerel car/bus etiketleriyle eşleyip IoU=0,50'de AP/mAP ve %25 güven eşiğinde precision/recall/F1 hesaplıyor; CUDA görünmüyorsa yanlışlıkla CPU sonucunu GPU gibi raporlamayıp duruyor. Araç RTX 2050 üzerinde çalıştırıldı; sonuçlar `data/evaluation/traffic_video4_sample/preliminary_metrics.json` içine yazıldı.
- Bu iki kolay kesitte YOLO26s ve RT-DETR-L için car/bus mAP@50 **1,00**, %25 eşiğinde precision/recall/F1 **1,00** çıktı (6/6 TP, FP=0, FN=0). Bu skor örnek seçiminin küçük ve kolay oluşundan güçlü biçimde etkilenir; sadece ölçüm hattının çalıştığını gösterir, proje geneli doğruluk değildir. Yaya, motosiklet ve kamyon için bu örnekten hiçbir metrik çıkarılamaz.
- README ve veri notlarına kapsam/yeniden üretme komutları eklendi; birleşik rapor artık küçük pilotu “ölçülmedi” diye gizlemiyor ama mAP değerinin proje geneli sonucu olmadığını açıkça belirtiyor. `git diff --check` başarılı, paket kurulmadı. Genel ilerleme yaklaşık **%71** oldu; sırada sahne çeşitliliğini ve hedef sınıfları artıran etiketli örnek kümesi var.

### 2026-11-29 — Elle etiketli örneğe yaya, motosiklet ve kamyon ekleme

- Videoda sabit 3 saniye aralıklı kareler görsel olarak tarandı. 12. saniyede tek yaya, sürücüsü üzerinde bir motosiklet ve iki kamyonun net olduğu kesitler seçildi. Önceden olan 15. ve 28. saniye car/bus kesitleri korundu. Beş kesit toplam **10 GT kutusu** içeriyor: yaya 1, motosiklet+sürücü 1, kamyon 2, otomobil 4, otobüs 2. Kutular model önerilerini kopyalamadan elle çizildi ve görüntü üzerine bindirilip kontrol edildi.
- Farklı sınıflar farklı kesitlerde bulunduğundan evaluator artık `class_scopes.json` ile her sınıfın yalnız kendi hedef kesitlerini ölçüyor. Her sınıf için AP50 ve %25 güven eşiğinde precision/recall/F1 raporlanıyor. Ortak kapsamlı görüntü seti olmadığından tek bir beş sınıflı mAP değeri üretilmiyor. Sonuç dosyası `preliminary_metrics.json` yenilendi.
- RTX 2050 pilot sonucu (per-class AP50 hepsi 1,00, küçük örneğe özgü): YOLO26s'nin motosiklet sınıfında P=0,50/R=1,00/F1=0,67 sonucu bir ek hatalı kutu içerdi; RT-DETR-L'nin kamyon sınıfında P=0,40/R=1,00/F1=0,57 sonucu üç ek hatalı kutu içerdi. Diğer seçilen sınıf/karelerde eşik bazlı değerler 1,00 çıktı. Yalnızca 10 kolay seçilmiş nesneye dayandığı için bu skorlar performans iddiası değildir; amaç sınıf kapsamını ve evaluator akışını genişletmektir.
- Görüntü kesitleri doğrulanmamış kaynak videodan üretildiği için yerel ve Git dışı tutuluyor. Yeniden oluşturma aracı, evaluator, JSON raporu, README ve veri notları güncellendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%72**; sonraki ihtiyaç her beş sınıfın aynı rastgele seçilmiş karelerde tamamen etiketlenmesidir.

### 2026-11-29 — Ortak değerlendirme karelerini hazırlama

- Trafik videosunun 0–30 saniye arası kareleri 5 saniyelik aralıklarla görsel olarak incelendi. Kadrajda çok sayıda küçük araç olduğu görüldü; bu nedenle eksik etiketli tam karelerden mAP üretmek yanıltıcı olur.
- `scripts/sample_evaluation_frames.py` eklendi. Varsayılan 3 saniye aralıkla tüm videodan tekrarlanabilir tam kare örnekleri ve kaynak/video bilgilerini içeren `manifest.json` üretir. Bu, etiketleme için hazırlanmış veri kaynağıdır; kareler henüz etiketli değildir ve metrik hesabına sokulmaz.
- Kareler, kaynak videonun lisansı doğrulanana kadar Git dışında tutuluyor. Yeni paket kurulmadı. Genel ilerleme **yaklaşık %72** olarak kaldı; sonraki alt adım örneklenen kareleri gözden geçirip bütün hedef nesneleri aynı kapsamda etiketlemek.

### 2026-11-29 — GPU destekli etiket önerileri

- Bu çalışma alanının varsayılan sandbox'ında NVIDIA aygıtı görünmüyordu; salt okunur yükseltilmiş kontrolle sürücünün ve RTX 2050'nin çalıştığı doğrulandı. Mevcut sanal ortam CUDA 13.0 derlemeli PyTorch ile GPU'yu gördü. Hiçbir sürücü/paket kurulmadı.
- 11 ortak değerlendirme karesi için YOLO26s'nin 960 piksel girişte, 0,05 güven eşiğinde kutu önerileri üreteceği betik eklendi. JSON ve kutulu önizlemeler ayrı taslak dosyalardır; yer-gerçeği etiketi sayılmaz. Yanlış kutuların düzeltilmesi ve kaçırılan nesnelerin eklenmesi gerekiyor.
- Betik RTX 2050 üzerinde çalıştırıldı: 11 karede toplam **680 taslak kutu** önerdi (otomobil 506, kamyon 143, yaya 17, otobüs 13, motosiklet 1). Bunlar YOLO'nun kendi tahminleri olduğundan GT değildir ve doğruluk/mAP hesabında kullanılmadı. Taslak önizlemeleri yerel, Git dışı dosyalardır.
- Web analiz akışına tespit+takip, özet hesapları ve MP4 kodlamasını kapsayan süre/FPS ölçümü eklendi; değer ekranda ve indirilebilir JSON raporunda görünür. Bu oturumda web arayüzünden tam video yeniden çalıştırılmadı, dolayısıyla uçtan uca FPS değeri henüz elde edilmedi.
- Genel ilerleme yaklaşık **%72**; elle doğrulanmış etiketler, ortak kapsamlı model metriği ve uygulama FPS ölçümünün gerçek çalıştırması kaldı. Yeni paket kurulmadı.

### 2026-11-29 — Uygulamanın uçtan uca FPS ölçümü

- Web uygulaması varsayılan 31 saniyelik trafik videosuyla açıldı; ilk karede donanım **NVIDIA GeForce RTX 2050** olarak doğrulandı ve kullanıcı arayüzündeki “Tüm videoda nesne tespiti ve takibi yap” akışı çalıştırıldı.
- Tespit/takip, ardıl analizler, kutuların tüm karelere çizilmesi ve MP4 kodlaması dahil **938 kare 58,77 saniyede** işlendi: uçtan uca **15,96 kare/sn**. Bu değer dosya yükleme sürecini ve tarayıcıda oynatmayı kapsamaz; ham dedektör FPS'inden farklıdır.
- Arayüzde tamamlanma durumu, donanım, kare sayısı ve ölçülen hız görünür oldu. Bu çalışma, hız ölçümünü gerçek uygulama akışında doğruladı; tespit doğruluğunu doğrulamaz. Genel ilerleme yaklaşık **%73** oldu. Yeni paket kurulmadı.

### 2026-11-29 — Tekrarlı FPS ölçümü ve risk klibi incelemesi

- Aynı 31 saniyelik video uygulamanın GPU akışında ikinci kez işlendi: RTX 2050, **938 kare / 57,77 saniye / 16,24 kare/sn**. İlk ölçüm 15,96 kare/sn idi; iki çalıştırma arasındaki fark 0,28 kare/sn. Bu iki sonuç bu video ve mevcut bilgisayar için yaklaşık 16 kare/sn uçtan uca hızın tekrarlanabildiğini gösteriyor; farklı video/ayarlar için garanti değildir.
- Uygulamada analiz üçüncü kez çalıştırıldı: **938 kare / 58,93 saniye / 15,92 kare/sn**. Üç ölçüm (15,96; 16,24; 15,92 FPS) bu video ve bilgisayarda yaklaşık **16,04 FPS ortalama** veriyor; farklı video/ayarlar için garanti değildir.
- 27,9 saniyelik `oto #273 + moto #277` klibi açıldı fakat bağlantı kesilince tamamı izlenemedi; mevcut etiketi **Belirsiz** olarak kaldı. Sunucu yeniden açıldıktan sonra 10,4 saniyelik `oto #76 + kamyon #109` klibinin tamamı izlendi. Yakın görünen araçlar ve örtüşen kutular nedeniyle tehlike kararı güvenilir değildi; bu aday video bazlı etikete **Belirsiz** olarak eklendi. Henüz net bir pozitif/negatif risk etiketi veya risk metriği yok.
- Kısa klip seçimi/oynatımı sırasında sunucu bağlantısı tekrar kesildi. Bu oturumda kök neden belirlenemedi; mevcut çalışma sürecinin durduğu sunucu kayıtlarında görüldü, ancak kayıtlar Python hatası göstermedi. Genel ilerleme yaklaşık **%73** olarak kaldı. Paket kurulmadı.

### 2026-11-29 — Web sunucusunun kalıcı oturumda yeniden açılması ve dördüncü FPS ölçümü

- Sunucu bağlantı kesilmesinin çalışma ortamının başlattığı arka plan süreçlerini kapatmasıyla ilişkili olduğu görüldü. Uygulama, kullanıcı oturumuna bağlı geçici `systemd --user` servisiyle `127.0.0.1:8502` adresinde açıldı; servis etkin ve HTTP 200 yanıtı verdi. Böylece uygulama tarayıcıda tekrar yüklenebildi. Paket kurulmadı; servis yalnızca yerel bilgisayarda dinliyor.
- Tarayıcıdan `traffic_video4.mp4` yeniden analiz edildi: **938/938 kare**, RTX 2050, **55,30 saniye**, uçtan uca **16,96 kare/sn**. Önceki üç ölçümle birlikte dört çalıştırmanın ortalaması **16,27 kare/sn** oldu (15,96; 16,24; 15,92; 16,96). Bu değerler yalnızca bu video ve donanım/ayarlar için gözlemdir; doğruluk ölçütü değildir.
- Uygulama sonuç sayfası tarayıcıda doğrulandı; çizgisel sayım, zaman aralıklı ve sol/sağ yoğunluk grafikleri, risk aday tablosu ve JSON rapor bağlantısı görünür. Risk adayı 10,4 saniye seçiliydi ve daha önceki görsel incelemeyle **Belirsiz** etiketi korunuyor. Net pozitif/negatif risk etiketi olmadığı için risk precision/recall/F1 hâlâ hesaplanamaz.
- Genel ilerleme **yaklaşık %73** olarak kaldı. Sonraki parça, risk adaylarını klip üzerinden güvenilir biçimde etiketlemeye devam etmek; web sunucusunun yerel oturumda çalıştırılması ve dördüncü FPS ölçümü tamamlandı. Yeni paket kurulmadı.

### 2026-11-29 — Risk adayı puan eşiğiyle P/R/F1 incelemesi

- Risk değerlendirme alanına 35–100 arası ayarlanabilir puan eşiği eklendi. Net biçimde “tehlikeli yakınlaşma” veya “tehlikeli değil” olarak etiketlenen listelenmiş adaylarda TP/FP/FN/TN ile precision, recall ve F1 hesaplanıyor; “Belirsiz” ve “İncelenmedi” etiketleri hesap dışında tutuluyor.
- Eşik üstü/altı tahmin CSV'ye ekleniyor ve JSON raporunda ölçüm eşiği, örnek sayısı, karışıklık sayıları ve metrikler yer alıyor. Arayüz ve README, sonuçların en yüksek puanlı 20 adayla sınırlı olduğunu ve tüm video metriği olmadığını açıkça belirtiyor.
- Mevcut video için net pozitif/negatif etiket sayısı yeterli değil; bu nedenle uygulamada metrikler henüz boş/hesaplanmadı durumunda kalmalı. İki mevcut “Belirsiz” etiketi değiştirilmedi. Bu geliştirme metrik üretme yolunu tamamlıyor ama risk modelinin doğruluğunu kanıtlamıyor.
- `app.py`, README ve bu günlük güncellendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%74**; sonraki adım net risk etiketlerini çoğaltmak ve ayrıca aday göstermeyen video zamanlarını da inceleyerek kaçırmaları ölçmek.

### 2026-11-29 — Risk metriklerinde tek sınıf yanılgısını önleme

- Yeni arayüz ilk yüklemede bir net etiketli aday olduğu için %100 P/R/F1 gösterdi. Bu, pozitif ve negatif örnek yokken yanıltıcıydı; metrik hesaplaması artık her iki etiket sınıfından da en az bir net örnek bulunmasını şart koşuyor. Aksi halde metrikler `—` olarak görünür ve JSON durumu yetersiz örnek sayısını belirtir.
- Kalıcı risk JSON'unda 10,4 saniyelik `oto #76 + kamyon #109` etiketi “Tehlikeli yakınlaşma” kalmıştı; önceki klip inceleme kaydı ise güvenilir karar verilemediği için “Belirsiz” diyordu. Dosya bu gözlemle tutarlı olacak şekilde düzeltildi. 27,9 saniyelik aday da “Belirsiz” olarak kaldı.
- Bu adım tek-etiketli örnekten çıkarılabilecek aşırı iddiayı engelliyor; yeni bir gerçek risk metriği üretmiyor. Yeni paket kurulmadı; genel ilerleme yaklaşık **%74**.

### 2026-11-29 — Risk metriği düzeltmesini gerçek analiz akışında gözden geçirme

- Uygulama yenilenip 31 saniyelik videoda tekrar çalıştırıldı: **938 kare**, NVIDIA RTX 2050, **17,77 kare/sn** uçtan uca. Beş ölçümün ortalaması **16,57 kare/sn** oldu (15,96; 16,24; 15,92; 16,96; 17,77). `README.md` ölçüm listesi ve ortalaması yenilendi.
- Tarayıcıda risk ölçüm alanı kontrol edildi: tutarsız 10,4 saniye etiketi “Belirsiz” olarak yüklendi; net etiketli aday sayısı **0**, precision/recall/F1 **—** görünüyor. Böylece tek sınıflı %100 gösterimi giderildi.
- 5,1 saniyelik adayın 4 saniyelik kutulu klibi incelendi. Sahne yoğun ve iki araç arasındaki etkileşimi güvenilir biçimde ayırt etmek mümkün olmadığından aday **etiketlenmeden** bırakıldı. Belirsiz görüntüden net etiket türetilmedi.
- Genel ilerleme yaklaşık **%74** olarak kaldı. Bir sonraki iş, net biçimde değerlendirilebilen daha uzun/başka sahne içeren bir trafik videosu seçerek risk pozitif/negatif örneklerini artırmak; ayrıca aday listesi dışındaki zamanları örneklemek.

### 2026-11-29 — Parça 6: Ani durma adaylarını hareket izlerinden çıkarma

- Proje tanımındaki ani durma gereksinimi için her takipli otomobil, kamyon, otobüs ve motosikletin ardışık karelerdeki merkez hareketi analiz ediliyor. İz önce kutu yüksekliğine göre ölçeklenmiş bir minimum hızla ilerlemeli; sonraki 0,6 saniyede birden fazla gözlem boyunca hızı çok düşmeli ve önceki hızının en fazla dörtte biri olmalı. Kesintili izler ve yaya sınıfı değerlendirmeye alınmıyor.
- Uygulama sonuçlarına `Ani durma olay adayları` tablosu eklendi. Her satır zaman, takip ID'si/sınıf, durma öncesi ve sonrası piksel hızı ile kanıt süresini raporluyor. Birleşik JSON raporu da adayları içeriyor. Arayüzde trafik ışığı/kuyruk gibi nedenlerin de durmaya yol açabileceği açıklandı; bu bir kaza ya da acil fren doğrulaması değildir.
- Hesaplama her karede tüm geçmişi baştan taramak yerine yalnızca belirtilen 0,8 saniyelik öncesi ve 0,6 saniyelik sonrası aralıkları kullanıyor; uzun izlerde gereksiz aramayı azaltmak için sıralı kare zamanlarından pencere seçiliyor.
- Ters yön olayı henüz eklenmedi; sabit kamera ve yol yönü kullanıcı tarafından belirlenmeden görüntü akışından tek başına güvenilir ters yön sınıfı çıkarılamaz. Bir sonraki alt adım beklenen yön ayarını ve o yöne karşı hareket eden izlerin aday listesini tasarlamak.
- `app.py`, README ve bu günlük güncellendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%75** olarak güncellendi; adayların kalibrasyonu ve elle doğrulaması yapılmalı.

### 2026-11-29 — Parça 6: Görüntü bölgesindeki akışa göre ters yön adayları

- Her görüntü yarısı için en az 0,8 saniye süren ve en az 12 piksel/sn hız gösteren araç izleri kullanılıyor. Aynı bölgedeki en az dört kararlı iz içinden en tutarlı yön kümesi bulunuyor; küme bölgedeki izlerin en az %70'ini kapsıyorsa, baskın yöne kosinüs benzerliği −0,75 veya daha düşük olan iz ters yön adayı sayılıyor.
- Aday tablosu video zamanı, ID, sınıf, görüntü yönü, o bölgedeki baskın yön, yön karşıtlığı ve iz süresini gösteriyor. Kayıtlar JSON raporuna eklendi. Yön uzlaşması yoksa aday üretilmiyor; bu “ters yön yok” anlamına gelmiyor.
- Bu ilk sürüm, şerit ayırıcısının sol/sağ tarafını akış bölgesi olarak kullanır. Kavşaktaki dönüşler veya aynı görüntü yarısındaki karşılıklı trafik uzlaşmayı düşürebilir; kamera perspektifi için kalibre edilmiş yol geometrisi hâlâ gerekli.
- Ani durma ve ters yön adayları aynı analiz akışına ve web raporuna eklendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%80** olarak güncellendi; sonraki aşama bu iki aday türünü videoda gözle inceleyip eşikleri ayarlamak, sonra net referans etiketleriyle P/R/F1 üretmek.

### 2026-11-29 — Ani durma/ters yön çıktısını gerçek videoda gözlemleme

- `traffic_video4.mp4` yeni olay koduyla web uygulamasında tekrar analiz edildi: RTX 2050 üzerinde **938 kare / 54,37 saniye / 17,25 kare/sn**. Toplam altı uçtan uca ölçümün ortalaması **16,68 kare/sn** oldu (15,96; 16,24; 15,92; 16,96; 17,77; 17,25); README güncellendi.
- Ani durma adayı çıkmadı. Ters yön adayı da çıkmadı; fakat bölgesel tanı tablosu verinin yeterli olduğunu gösterdi: sol görüntü bölgesinde **94 kararlı iz ve %96** ortak yön uzlaşması (çapraz aşağı-sola), sağ bölgede **104 iz ve %97** (çapraz yukarı-sola). Bu video çalıştırmasında karşı akış bu eşikleri aşmadı.
- Sonuç yalnızca bu tek 31 saniyelik sahne için gözlemdir; olay tespitinin doğruluğu veya duyarlılığı değildir. Elle doğrulanmış durma/ters yön pozitifleri bulunmadığından P/R/F1 ölçümü hâlâ yapılamıyor. Paket kurulmadı; genel ilerleme **yaklaşık %80** kaldı.

### 2026-11-30 — Takip IDF1 ölçüm hattını hazırlama ve gerçek videoda çalıştırma

- Uygulama sonuçlarına her kare için kutu, sınıf, güven ve takip ID'sini içeren `takip_tahminleri.json` dışa aktarma düğmesi eklendi. İz oluşmayan tespitler de `track_id: null` ile dışa aktarılıyor; böylece ölçümde tahmin fazlaları kaybolmuyor.
- `scripts/evaluate_tracking_sample.py`, SciPy veya yeni paket gerektirmeyen dikdörtgen Macar algoritmasıyla kare içi IoU eşleşmesi ve global kimlik eşleşmesi yaparak IDTP/IDFP/IDFN ve IDF1 hesaplıyor. Kapsamı elle etiketlenen kare/sınıflarla sınırlı; sonuç HOTA değildir.
- `data/evaluation/traffic_video3_tracking/README.md` başlangıç seviyesinde anotasyon JSON biçimini, motosiklet+sürücüyü tek kutu sayma kuralını ve çalıştırma komutunu açıklıyor.
- Kısa gerçek trafik videosu web uygulamasında RTX 2050 üzerinde analiz edildi: **251 kare, 11,04 sn, 22,74 kare/sn**. Sonuç tablosu motosiklet için 187 karelik tespit ve 3 tahmini ID bildirdi. Bunlar referans etiketi olmadığından IDF1 veya doğru motosiklet sayısı değildir. Uygulama ekranında tahmin JSON indirme düğmesi görüldü; tarayıcı indirme işlemi bu oturumda doğrulanamadı.
- Bu klipte ayrıca 1 ani durma ve 2 ters yön adayı oluştu. Kare klipleri elle incelenip referans etiketlenmeden gerçek olay sayılmayacaklar; kısa kavşak sahnesi yön modeli için de farklı hareketleri içeriyor.
- Yeni paket kurulmadı. IDF1 hesaplama altyapısı ve dokümantasyon tamamlandı, etiket dosyası henüz yok. Ağırlıklı aşama puanlarının toplamına göre genel ilerleme **yaklaşık %85**.

### 2026-11-30 — IDF1 için ilk motosiklet referans karelerini etiketleme

- `scripts/sample_evaluation_frames.py` ile `traffic_video3.mp4` videosundan 0–8 saniyeleri kapsayan dokuz tam çözünürlüklü kare ve manifest üretildi. Video Zenodo kaydındaki lisans/atıf notlarıyla kullanılıyor.
- 4, 5, 6, 7 ve 8. saniye kareleri tek tek gözden geçirildi. Görünen motosiklet ve üzerindeki kişiler tek `moto_A` nesnesi olarak, aynı sınırlayıcı kutu kuralıyla `ground_truth.json` içine kaydedildi. Beş seçilmiş kare ve yaklaşık elle çizilmiş kutular yalnızca pilot ölçüm içindir; proje geneli doğruluk iddiası değildir.
- Uygulama çalıştırması motosiklet için üç tahmini ID göstermişti. Bu beş referans karesi kimlik parçalanmasını incelemek için hazır; fakat tahmin JSON’u bu turda yerel dosyaya alınamadığından IDF1 sayısı henüz üretilemedi. İndirme düğmesi uygulamada var, indirme oturumunun dosya kaydı doğrulanamadı.
- Genel ilerleme **yaklaşık %87** olarak güncellendi: takip referans etiketlemesi başladı; IDF1 komutu ve beş karelik pilot hazır. Tam kapsamlı metrik, kutuların gözden geçirilmesi ve tahmin JSON’unun puanlayıcıya verilmesi kaldı.

## Proje ilerleme özeti — 2026-11-30

Yüzde, parçaların yaklaşık iş ağırlıklarına göre tahminidir; doğruluk metriği değildir.

| Aşama | Ağırlık | Tamamlanma | Durum |
|---|---:|---:|---|
| Proje temeli, video/veri girişi ve web arayüzü | %20 | %20 | Tamamlandı |
| Nesne tespiti ve işlenmiş video çıktısı | %15 | %15 | Tamamlandı |
| Nesne takibi ve sınıf/ID kararlılığı | %20 | %20 | Dokuz seçilmiş motosiklet karesinde pilot IDF1=1,00; farklı sahne/sınıf ve tam kapsam doğrulaması kaldı |
| Geçiş sayımı ve zaman/şerit yoğunluğu | %15 | %10 | Özellikler çalışıyor; kamera/geometri kalibrasyonu ve sayım doğrulaması kaldı |
| Hareket ve yakınlaşma riski analizi | %20 | %15 | Yakınlaşma puanı/etiketleri ve olası örtüşen iz uyarısı, ani durma ve yerel baskın yöne göre ters yön adayları var; kamera kalibrasyonu, daha fazla etiket ve video geneli doğrulama kaldı |
| Modelleri karşılaştırma, başarı ölçümü ve teslim raporu | %10 | %10 | COCO val2017'nin aynı 142 görüntülük altkümesinde ortak mAP@50 ölçüldü; trafik alanına özgü etiketli test kümesi, HOTA ve tam kapsamlı IDF1 kaldı |
| **Toplam** | **%100** | **yaklaşık %90** | **Geliştirme sürüyor** |

### Kalan ana işler

1. Yakınlaşma adaylarını gerçek video kareleri üzerinde elle etiketlemek; eşik bazlı precision, recall ve F1'i daha fazla örnekle incelemek, aday göstermeyen zamanları da kapsayıp kaçırmaları ölçmek.
2. İki videodaki küçük motosiklet IDF1 pilotlarını daha fazla farklı iz, zaman, sahne ve sınıfa genişletmek; HOTA veya tam kapsamlı takip değerlendirmesi üretmek ve ID bölünmelerini izlemek.
3. Yoğunluk, yön ve şerit sayımını kamera perspektifine göre kalibre etmek.
4. Farklı karelerde bütün hedef sınıfları birlikte eksiksiz etiketleyip ortak kapsamlı YOLO/RT-DETR mAP@50 kümesi oluşturmak.
5. Web uygulamasının analiz raporu ve son teslim görünümünü tamamlamak.


### 2026-11-30 — IDF1 pilotunu genişletme ve yinelenen motosiklet ID’sini bastırma

- 0–8. saniyeler için 17 tam çözünürlüklü kare çıkarıldı; 4–8. saniyelerdeki motosiklet ve üzerindeki kişiler dokuz karede tek nesne olarak elle etiketlendi. Bu, yalnızca bir motosiklet izi için küçük pilot örnektir.
- Uygulama, önceki 8 saniyelik kavşak videosunun 251 karesini RTX 2050 üzerinde 52,69 saniyede işledi (**4,76 kare/sn uçtan uca**). Sonuç motosiklet için 187 tespit karesi ve iki görünen ID bildirdi. Komut satırındaki kısıtlı oturum NVIDIA sürücüsünü göremedi (`nvidia-smi` başarısız, PyTorch CUDA kullanılamıyor); aynı çalıştırmanın uygulama sonuç ekranı ise **NVIDIA GeForce RTX 2050** gösteriyor. Dolayısıyla bu analiz GPU’da gerçekleşti; terminal kontrolü donanım görünürlüğünü doğrulayamıyor.
- Beş tam saniye karesindeki ilk IDF1 hesabı **0,80** çıktı. Yarım saniyelik kareleri de gözden geçirince 135. karede ID 38’in motosiklet+sürücü kutusunun neredeyse tamamı ID 24’ün daha büyük motosiklet kutusu içinde kaldığı görüldü; görüntüde bu aynı motosiklet üzerinde yinelenen ikinci etiketti. Bu kareyi yer-gerçeğine ekledim.
- Kısa ID birleştirmesinden sonra, uzun iz içine en az üç kare boyunca en az %92 oranında giren, 12 kareden kısa ikinci motosiklet izi gizlenecek ek kural yazıldı. Uygulamada RTX 2050 ile yeniden analizden sonra motosiklet tespitleri 187’den **182 kareye**, benzersiz moto ID’si 2’den **1’e** indi. Bu videoda 251 kare 52,93 saniyede işlendi (**4,74 kare/sn uçtan uca**).
- Yarım saniye aralıklı dokuz referans kareyle tekrar hesapta IDTP=9, IDFP=0, IDFN=0 ve **IDF1=1,00** elde edildi (`idf1_result.json`). Aynı sahneye göre kural geliştirilmiş olduğundan bu sonuç bağımsız doğrulama değildir. İç içe kutular başka bir sahnede gerçekten farklı iki motosikleti kapsayabileceği için bastırma kuralı farklı kliplerde ayrıca gözden geçirilmeli. HOTA, diğer sınıfların IDF1’i ve temsil edici test sonucu hâlâ yoktur.
- `predictions.json`, `ground_truth.json`, `idf1_result.json`, yarım saniyelik 17 görüntü/manifest, uygulama açıklaması ve bu günlük güncellendi. Yeni yazılım kurulmadı. Ağırlıklı aşama tablosuna göre genel ilerleme yaklaşık **%89**; sonraki anlamlı parça farklı sahne ve örneklerde takip etiketlerini genişletip kısa ID birleştirmelerinin yanlış eşleşme yapıp yapmadığını incelemektir.


### 2026-11-30 — Motosiklet takip pilotunu daha sık örnekleme

- Önceki pilotta 4–8 saniye arası yalnızca saniyelik kareler değerlendiriliyordu. Aynı kısa ID kuralını daha yakından incelemek için aralığı 0,5 saniyeye indirdim ve videonun 0–8 saniyeleri için 17 tam çözünürlüklü kareyi manifest ile kaydettim.
- 4–8 saniye arasında yarım saniye aralıklı dokuz karede motosiklet+sürücü/yolcular tek nesne olarak elle etiketlendi; 4,5 saniyedeki yinelenen ID karesi dahil edildi. Yenilenen tahminlerle IDTP=9, IDFP=0, IDFN=0 ve IDF1=1,00 (`iou=0.5`) ölçüldü.
- Kapsam hâlâ tek bir motosiklet izi ve tek kavşak sahnesidir; seçilen kare aralığında yakalanmayan kutu hatalarını ve başka motosikletleri ölçmez. 1,00 sonucu proje geneli takip doğruluğu olarak sunulamaz. HOTA ve diğer sınıflara ait IDF1 hâlâ yoktur.
- Ölçüm yönergesi, README, uygulamanın başarı ölçütü açıklaması ve günlük güncellendi. Bu ek örnekleme genel ilerleme puanını değiştirmedi; mevcut yaklaşık **%89** tahmini korundu çünkü farklı sahne/sınıflar ve risk/şerit doğrulaması hâlâ eksik.

### 2026-11-30 — İkinci trafik sahnesinde IDF1 pilotu

- `traffic_video4.mp4` yoğun kavşak örneği uygulamanın web arayüzünde RTX 2050 ile analiz edildi; 938 karelik tahminler `data/evaluation/traffic_video4_tracking/predictions.json` olarak ayrı kaydedildi. Uygulama sonuç ekranı tam analiz hızını 3,17 kare/sn gösterdi.
- Scooter ve sürücünün birlikte tek motosiklet sayıldığı 8 kare (294, 295, 300, 315, 330, 345, 360, 375) tam çözünürlükte çıkarılıp gözle incelendi. İlk kaba yer-gerçeği kutularının fazla geniş kaldığı fark edildi; görüntüler yeniden kontrol edilerek yaklaşık elle çizilmiş kutular düzeltildi. Sekiz referans nesne `ground_truth.json` içinde saklandı.
- IoU 0,50 eşiğinde ikinci sahnenin küçük IDF1 pilotu **IDTP=7, IDFP=1, IDFN=1, IDF1=0,875** verdi. Videoda scooter ilk görünürken ID 124'ten ID 128'e geçti; seçilmiş sonraki karelerde ID 128 sürdü. Kutu anotasyonları yaklaşık ve bağımsız ikinci gözle kontrol edilmediğinden bu sonuç yalnızca tek iz/sekiz kare için ön ölçümdür, proje geneli başarı değildir.
- Önceki örnek videodaki seçilmiş tek iz pilotuyla bu ikinci sahne pilotunu artık ayrı tutuyoruz. Kod incelemesinde mevcut kısa iz birleştirme kuralının bu ID geçişinde kutu boyutu oranı 1,69 olduğu için reddettiği görüldü (eşik 1,60); son kare merkezlerinin tahmini hareket uzaklığı 30,96 piksel (izin 65,61), öngörülen IoU ise 0,40 (asgari 0,25). Bu, ID geçişi için somut olası nedeni belirliyor. Eşiği artırmak yakın iki motosikleti yanlış birleştirebilir; değişikliği farklı izlerde karşılaştırmadan yapmadım.
- İkinci video README’si, kare manifesti, referans kutuları, metrik JSON’u ve bu günlük güncellendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%89** olarak kaldı; kapsamlı IDF1/HOTA, çok sahneli kutu değerlendirmesi, risk etiketleri ve kalibrasyon hâlâ yapılmalı.


### 2026-11-30 — Kısa motosiklet ID kopmasını giderme

- Önceki iki videonun tam video tahminlerini taradım. 1,60 mevcut kutu ölçek eşiğini 1,75 olarak gevşetmek traffic_video4 içinde yalnızca 124→128 eşleşmesini açtı; traffic_video3'te başka aday oluşmadı. Eşleşme için merkez hareketi ve öngörülen IoU koşulları aynı şekilde korundu.
- `app.py` içindeki `merge_short_motorcycle_tracklets` bu bulguya göre güncellendi. Gerçek analiz tahminlerini yeniden üretmek yerine kayıtlı 938 kare tahminlerine güncel fonksiyonu çevrimdışı uyguladım: motosiklet ID sayısı 6'dan 5'e indi, 124 ve 128 aynı iz oldu. Tam video Streamlit analizi yeni sürümle henüz yeniden çalıştırılmadı.
- Aynı motosikletin ilk görünme karesi 294 dahil 8 karelik IDF1 **0,875** kaldı; çünkü o ilk karedeki tahmin kutusu elle çizilmiş referansla IoU 0,50 eşiğini geçmiyor. Bu, devam karelerindeki ID kopmasından ayrı bir kutu/tespit sorunudur. İlk kare dışındaki sonraki 7 seçilmiş karede IDF1 **1,00** (IDTP=7, IDFP=0, IDFN=0) oldu. Küçük ve tek izli bu altküme genellenebilir başarı değildir.
- İkinci video değerlendirme notu, gerçek yeni analiz tahminleri ve iki altküme metriği kaydedildi. Yedi devam karesinde IDF1=1,00, sekiz karede ilk kutu eşleşmesi nedeniyle 0,875 sonucu korundu. Günlük/tablo genel ilerlemesi yaklaşık **%89** kaldı; eşik daha fazla sahne/iz üzerinde gözden geçirilmeli, HOTA ve kapsamlı değerlendirme eksik. Yeni paket kurulmadı.

### 2026-11-30 — İstenen proje ölçütlerine göre durum denetimi

Proje kapsamını yeniden kontrol ettim ve sonraki işleri başarı ölçütlerine göre sıraladım:

| İstenen çıktı/ölçüt | Mevcut durum | Eksik kalan doğrulama |
|---|---|---|
| Otomobil, kamyon, otobüs, motosiklet ve yaya tespiti | Web uygulamasında beş sınıf çalışıyor; YOLO26s/RT-DETR-L COCO val altkümesinde mAP@50 ölçüldü | Uzak/küçük nesne hataları biliniyor; trafik videosuna özgü eksiksiz etiketli küme ve alan mAP'i yok |
| Video boyunca takip kimliği | ByteTrack ve kısa motosiklet iz birleştirmesi çalışıyor; ikinci videoda 938 karelik yeniden analiz ID sayısını 6'dan 5'e indirdi | IDF1 yalnızca iki tek motosiklet izinde küçük ve seçilmiş kare örneklerinde ölçüldü; temsil edici IDF1/HOTA yok |
| Geçiş, yön ve yoğunluk | Sanal çizgi, sol/sağ bölge ve zaman aralığına göre yoğunluk tabloları var; saatlik aralık seçilebiliyor | Kamera/yol geometrisine göre şerit ve sayım kalibrasyonu yok |
| Ani durma, ters yön, tehlikeli yakınlaşma | Üç tür aday analiz ve görselleştirme var | Risk olaylarında yeterli net pozitif/negatif etiket olmadığından precision/recall/F1 hesaplanamıyor; adaylar doğrulanmış olay değil |
| Farklı detektörleri karşılaştırma | YOLO26s/RT-DETR-L aynı 142 COCO val görüntüsünde ortak mAP@50 ile ölçüldü; sonuçlar web uygulamasında ve JSON'da gösteriliyor | COCO genel sahne ölçümüdür; trafik alanı için yerel etiketli karşılaştırma ve HOTA/IDF1 kapsamı eksik |
| Video yükleme, takip ve analiz raporu veren web uygulaması | Streamlit arayüzü, yükleme/örnek video, kutulu çıktı, yoğunluk/risk tabloları, model karşılaştırma paneli ve JSON raporu çalışıyor | Son kullanıcı arayüzü/rapor düzenlemeleri kalıyor |
| FPS | Son tam video koşusu 938 karede GPU RTX 2050 üzerinde 16,05 kare/sn ölçtü | Tek video/tek çalışma ölçümü; 29,97 FPS kaynakta gerçek zamanlı hız düzeyinde değil |

**Sonraki öncelik:** risk adayları için net pozitif/negatif etiketleri artırıp eşik bazlı precision/recall/F1'i hesaplamak; ardından trafik videosuna özgü mAP için örnek karelerde tüm hedef nesneleri kapsayan yer-gerçeği etiketleri üretmek. COCO benchmark sonucu ve sınırları aşağıda kaydedilmiştir.

### 2026-11-30 — Risk adaylarında olası yinelenen kutu izini gösterme

- Son 0,3 saniyede eşzamanlı iz kutularının IoU örtüşmesi hesaplanıp risk tablosuna eklendi. Mevcut 20 adaydan ilk kontrolde 5'inde en az bir karede IoU ≥ %20 görüldü; sonraki zaman dizisi incelemesinde eşikteki bir aday daha bulundu, toplam 6 oldu. En yüksek örnek %57 ve 5 kareydi. Bu, çift ID veya fiziksel yakınlık ihtimalini incelemeye yarayan bir ipucudur; adayı otomatik silmez ve tehlike etiketi oluşturmaz.
- `traffic_video4_tracking/predictions_relinked.json` üzerindeki 20 aday yeniden üretildi ve yeni sütun doğrulandı. Kod derleme ve `git diff --check` başarılı; yeni paket kurulmadı. Kullanıcı için README'ye sanal ortamı etkinleştirme, Streamlit başlatma, durdurma ve ortamdan çıkma adımları eklendi.
- Son iki gündeki %89 sabitliği, ağırlıklı hesapta son web model karşılaştırması işinin zaten tam puanlı ölçüm/rapor aşamasına dahil edilmesinden kaynaklandı; ayrıca önceki her küçük teslimden sonra ağırlıkları tekrar gözden geçirmedim. Bu ölçüm takibi iyi açıklamıyordu. Risk inceleme kolaylığına 1 puanlık ilerleme işlendi; toplam yaklaşık **%90** oldu. Beş puanlık sonraki artış için yeterli net pozitif/negatif ve aday dışı yer-gerçeği etiketi gerekiyor; mevcut iki risk kaydı da “Belirsiz”, bu yüzden metrik uydurulmadı.


### 2026-11-30 — mAP@50 için ortak model-test kümesini hazırlama

- Gereksinim listesini tekrar kontrol ettim: beş hedef sınıf uygulamada çalışıyor fakat mAP@50 ölçülmedi. Var olan 5 küçük trafik kırpımı yalnızca sınıf-özel nesneler içerdiğinden tüm görüntülerdeki tüm sınıfları kapsayan ortak yer-gerçeği değildir; bu kırpımlardan ortak mAP çıkarmak doğru olmaz.
- Ultralytics belgelerindeki COCO128'i nihai skor için seçmedim: ilk COCO train2017 görüntülerinden alındığından COCO üzerinde önceden eğitilmiş modellerle bağımsız performans ölçümü sağlamaz. COCO2017 val etiket arşivini aldım ve beş sınıfta her biri 25 pozitif görüntü ile 20 hedef-sınıf-negatif görüntü seçen tekrarlanabilir altküme betiklerini yazdım. Aynı klasörde YOLO26s ve RT-DETR-L'yi `IoU=0.50`, 640px ve aynı görüntülerle kıyaslayan ölçüm betiği eklendi.
- Güvenli veri alma denemesinde etiket arşivi indirildi fakat `images.cocodataset.org` HTTPS sertifikasının ana makine adı doğrulanmadı. Sertifika kontrolünü atlamadım, yazılım kurmadım ve yarım etiket klasörünü temizledim. Görüntüler, manifest ve metrik henüz oluşturulmadığından bu ölçüm tamamlanmış sayılmıyor.
- Altküme sınıf oranlarına göre seçilmiştir; COCO `person` yalnızca yaya anlamına gelmez ve bu genel COCO ölçümü trafik kamerası başarısı değildir. Sonraki adım, görüntü deposuna güvenli bağlantı mümkün olunca 142 görüntüyü hazırlayıp ortak beş-sınıf mAP@50 sonuçlarını çıkarmak; trafik alanı performansı için yerel videoda ayrıca eksiksiz GT gerekir. Proje ilerlemesi yaklaşık **%89** kaldı; mAP ölçümü alınmadan yüzdelik artırmadım.

### 2026-11-30 — Ortak mAP@50 model karşılaştırması tamamlandı

- Resmî `images.cocodataset.org` sunucusunda TLS ana makine adı uyuşmazlığı çıktığı için sertifika kontrolünü atlatmadım. COCO val2017 arşivinin sabitlenmiş aynasından güvenli HTTPS `Range` istekleriyle yalnızca seçilen 142 JPEG alındı; arşivin tamamı indirilmedi. İndirme sırasında TLS doğrulaması açık ve ZIP CRC içerik denetimi etkin kaldı. Yeni Python paketi kurulmadı.
- COCO2017 doğrulama etiketleriyle beş hedef sınıfı (person, car, motorcycle, bus, truck) aynı 142 görüntüde değerlendirmek için YOLO26s ve RT-DETR-L aynı `imgsz=640`, `batch=4`, GPU RTX 2050 ayarlarıyla çalıştırıldı. YOLO26s mAP@50 **0,721197**, mAP@50:95 **0,540074**, precision **0,791196**, recall **0,624482**, model çıkarım hızı **84,15 kare/sn** verdi. RT-DETR-L mAP@50 **0,748165**, mAP@50:95 **0,563229**, precision **0,753202**, recall **0,667749**, model çıkarım hızı **17,32 kare/sn** verdi.
- Karşılaştırma raporu `data/evaluation/coco_val2017_subset/model_comparison.json` içine yazıldı; tekrar üretme ve yorumlama notları benchmark README’sine, başarı ölçütü metni web raporuna ve kök README’ye eklendi. COCO tabakalı genel sahne altkümesidir; `person` sınıfı sadece yaya değildir ve sonuç trafik kamerası alan doğruluğu sayılamaz. Yerel videodan tam etiketli mAP ve risk olaylarında precision/recall/F1 hâlâ eksiktir. Mevcut ağırlıklı toplam yaklaşık **%89** olarak kaldı; bu milestone model karşılaştırmasını güçlendirdi ama proje-özgü kalan ölçütleri tamamlamadı.

### 2026-11-30 — Model karşılaştırmasını web uygulamasında gösterme

- Gereksinim denetimi, YOLO26s/RT-DETR-L mAP karşılaştırmasının JSON ve README'de olmasına karşın web uygulamasında görünmediğini ortaya çıkardı. Uygulama başına kapalı açılan bir karşılaştırma paneli eklendi; açıldığında iki modelin mAP@50, mAP@50:95, precision, recall, çıkarım hızı ve sınıf bazlı AP@50 tablosu görüntüleniyor.
- Panelde ölçüm kümesinin 142 COCO görüntüsü olduğu, `person` sınıfının yalnızca yayaları kapsamadığı ve kare/sn değerinin yalnızca model çıkarımını ölçtüğü açıkça yazıyor. Böylece genel COCO skoru trafik kamerası sonucu gibi sunulmuyor.
- Mevcut Streamlit sunucusu kapalı olduğundan önce proje sanal ortamındaki mevcut Streamlit ile yalnızca `127.0.0.1:8501` üzerinde başlatıldı. Tarayıcı yenilenerek başlık, kapsam uyarısı, iki tablo ve YOLO26s/RT-DETR-L değerleri görsel olarak doğrulandı. Paket kurulmadı. Bu **5%’lik web karşılaştırma teslim parçası** tamamlandı; toplam ilerleme yaklaşık **%89** kaldı, çünkü risk P/R/F1 ve trafik alanı etiketli doğrulaması hâlâ ölçülmedi.

### 2026-12-01 — Eski risk etiketlerinin güncel aday metriğine karışmasını önleme

- Önceki oturumun video bazlı `risk_review` dosyasını güncel 20 risk adayıyla karşılaştırdım. İki kayıtlı etiketten biri mevcut iz/zaman anahtarıyla eşleşmiyor (`27,9 sn`, eski `moto #277`; güncel tahminde ID farklı). Önceden bu eski kayıt sessizce görünmeden kalabiliyordu.
- Risk inceleme alanına, kaydedilmiş ama güncel adaylarla eşleşmeyen etiket sayısını bildiren uyarı eklendi. Eski etiketler silinmiyor; yalnızca mevcut aday P/R/F1 hesabına katılmadıkları açıkça belirtiliyor. README'de de davranış açıklandı.
- Dosya özeti ve tahmin çıktısı karşılaştırmasıyla 1 eski kayıt eşleşmez, 1 kayıt eşleşir sonucu doğrulandı. Kod derleme ve `git diff --check` başarılı; yeni paket kurulmadı. Bu düzeltme değerlendirme verisinin izlenebilirliğini artırıyor; yeni etiket ya da risk doğruluk metriği üretmediği için toplam ilerleme **yaklaşık %90** olarak kaldı.

### 2026-12-01 — Risk doğrulaması için uygun yeni veri kaynağını araştırma

- Mevcut 31 saniyelik kavşak örneğinin kayıtlı iki risk incelemesi de “Belirsiz”; bu video tek başına yeterli risk doğrulaması sağlamıyor. Gerçek yol kenarı kamerası görüntüsü içeren Roundabout-TAU'yu buldum: 342 klip, 276 anomali ve 66 normal klip bildiriliyor; veri kartı MIT lisansı beyan ediyor. Fakat video arşivi 7,12 GB ve etiketleri ağırlıkla video düzeyinde soru-cevap/kategori; bu nedenle doğrudan nesne-çifti düzeyindeki risk P/R/F1 için yer-gerçeği yerine geçmez.
- DoTA'da 4.677 sürüş videosu için zamansal/mekânsal anomali etiketleri bildiriliyor; ancak bu, sabit yol kenarı kamerası yerine araç kamerası bakış açısına dayanıyor. Her iki kaynak da mevcut örnek videodan daha anlamlı olay verisi sunabilir; veri/özgün video hakları ve proje risk etiketleriyle uyumluluğu ayrıca denetlenmeli.
- Bu turda büyük arşiv indirilmedi ve yeni yazılım kurulmadı. Kaynaklar sıradaki veri seçimi için kaydedildi; risk başarısı ölçülmüş sayılmadı ve toplam ilerleme **yaklaşık %90** kaldı.

### 2026-12-01 — Roundabout-TAU etiketlerinin ölçüm kapsamını netleştirme

- Veri kartı ve birincil TAU-R1 makalesini ayrıntılı inceledim. Etiketlerde dört klip sınıfı var: normal (A), yön/işaret ihlali (B), yakın çarpışma/çarpışma (C) ve olağan dışı yol kullanımı (D). Anomalili klipler için olay zaman penceresi ve olay nesnesini görüntüde konumlandıran QA etiketleri de sunuluyor; makale 42 kliplik dengeli test bölümü bildiriyor.
- Bu yapı sabit yol kamerasında klip-düzeyinde A/C sınıflandırması ve risk adayının etiketli olay zamanına düşüp düşmediği için **tamamlayıcı olay-zamanı ölçütü** kurmaya uygun. Ancak kutu/iz kimliği ve hangi iki nesnenin risk oluşturduğu için yer-gerçeği sağlamaz; mevcut yakınlaşma eşleşmesinin doğrudan precision/recall/F1'i olarak sunulamaz. Etiket üretiminde insan incelemesi, GPT yardımı ve makine çıktısı düzeltmesi bulunduğundan QA tabanlı alt ölçütler de kapsamıyla raporlanmalı.
- Test klip listesi (~1,4 kB), zaman penceresi etiketleri (~93 kB) ve kategori etiketleri (~564 kB) küçük; bütün videoların ZIP arşivi **7,12 GB**. Kısıtlı terminalin DNS'i `huggingface.co` adresini çözemediği için hiçbir dosya indirilmedi. Yeni paket kurmadım. Sıradaki adım, indirme erişimi açıldığında yalnızca 42 test videosuna yetecek veri alma yolunu doğrulamak ve klip-zamanı ölçümünü nesne-çifti risk metriğinden ayrı tutmaktır; yüzde **%90** kaldı.

### 2026-12-01 — Risk adaylarını zaman dizisinde inceleme ve ayırıcı bilgisini ekleme

- Kayıtlı gerçek video ve ByteTrack tahminlerinde en yüksek 20 risk çiftinin her biri için adaydan 1 saniye önce/sonra üç karelik görünüm, tekrarlı örtüşme gösteren altı çift için de 0,25 saniye aralıklı 9 karelik yakın inceleme oluşturdum. Altı çiftin kutuları en az bir karede IoU ≥ %20 örtüşüyor. Bu görünüm olası aynı araca atanmış çift ID örneklerini işaret ediyor; özellikle otomobil/motosiklet örneğinde fiziksel yakınlık ihtimali de kaldığı için bunları doğrulanmış “tehlikeli değil” diye etiketlemedim.
- Risk fonksiyonu artık arayüzde ayarlanmış dikey ayırıcıyı alıyor ve her aday için kutu merkezlerinin ayırıcının aynı mı karşı tarafında mı olduğunu gösteriyor. Ayırıcıya göre eleme yapmıyor; bu çizgi perspektifli yol geometrisinin tam modeli değil ve karşıya geçiş tehlikeli bir olayı gösterebilir. Böylece olası yanlış eşleşme incelemeye açılıyor, olay otomatik gizlenmiyor.
- Kayıtlı tahminlerde 20 adayın tamamı için yeni alan üretildi; altı örtüşme adayı da kontrol edildi. `py_compile` ve `git diff --check` başarılı. Yeni paket veya video arşivi indirilmedi. Bu inceleme veriyi daha anlaşılır kıldı ama yer-gerçeği etiketi/metrik oluşturmadı; genel ilerleme **yaklaşık %90** kaldı.

### 2026-12-05 — Roundabout-TAU üzerinde ilk risk olayları baseline'ı

- Veri kümesinin resmi test bölümünden yalnızca A (normal) ve C (yakın çarpışma/çarpışma) sınıflarındaki 27 klip seçildi. 7,1 GB arşivin tamamı alınmadı; HTTP Range ile 471,5 MB arşiv içeriği seçilerek çıkarıldı (482,8 MB açılmış). Etiketler, kaynak bilgisi ve seçici çıkarma betiği projeye eklendi; ham MP4'ler `.gitignore` ile Git dışında bırakıldı. Yeni paket kurulmadı.
- `yolo26s.pt`, mevcut ByteTrack ayarı ve uygulamanın motosiklet/yaya sonrası işleme filtreleri RTX 2050 üzerinde çalıştırıldı. Süreyi yönetmek için her 5. kare örneklendi; FPS aynı oranda ölçeklenerek hız tahmini gerçek zamana uyarlandı. Toplam 5.049 örnek kare, yaklaşık 214 saniyede işlendi.
- Eşik taraması 35–100 arasında 5 puan adımlarıyla yapıldı. Uygulama varsayılanı 60'da klip/olay penceresi ölçütleri TP=3, FP=2, FN=16, TN=6; precision %60, recall %15,8, F1 %25 çıktı. Bu, risk yakalamanın iyileştirilmesi gerektiğini gösteriyor.
- Aynı test kümesinde eşik 35, TP=11, FP=4, FN=8, TN=4; precision %73,3, recall %57,9, F1 %64,7 verdi. Bu yalnızca eşik taramasının bu kümeye göre sonucudur; test kümesinden eşik seçip varsayılan yapmak doğru olmaz. Ayrıca normal kliplerin 4/8'inde alarm oluştu.
- Sonuçları klip/olay penceresi düzeyinde raporladım; veri kümesi araç çifti için yer-gerçeği vermediği için bunlar nesne-çifti risk metrikleri değildir. Tam kare uygulama akışından farklı olan 5-kare örnekleme de raporda açıkça yazıldı. Özet `data/evaluation/roundabout_tau/RESULTS.md`, tam çıktı `risk_evaluation.json`; 27 klibin kaynak anotasyonları ve tekrar indirilebilir seçici araç aynı klasör ağacında.
- İlk dış risk benchmark alt aşaması tamamlandı; genel ilerleme **yaklaşık %92** oldu. Sıradaki iş test bölümünü eşik seçimi için kullanmadan eğitim/doğrulama bölümlerini incelemek, risk olay pencerelerindeki kaçırmaları ve normal klip alarmlarını görsel olarak incelemek ve ardından yeni bir eşikte yalnızca resmi test raporunu üretmektir.

### 2026-12-08 — Train bölümünde risk eşiği kalibrasyonu ve web raporu

- Veri kümesinde resmi bir validation bölümü bulunmadığını doğruladım. Train split'inde 134 C ve 58 A klibi var. Sabit `seed=2026` ile 20 C + 20 A seçildi; 586,6 MB arşiv içeriği HTTP Range ile çıkarıldı, 7,1 GB arşivin tamamı alınmadı. Paket kurulmadı.
- Aynı YOLO26s/ByteTrack sonrası risk akışı RTX 2050'de 40 klip ve 3.758 örnek kare üzerinde 171,42 saniyede çalıştı. Train altkümesinde 35 eşiği, taranan 35–100 aralığında en iyi F1'i verdi: TP=10, FP=13, FN=10, TN=7; precision %43,5, recall %50, F1 %46,5. Sonuç 35 altındaki eşikleri kapsamıyor; bu değerin gerçek optimum olduğu söylenemez.
- Train'de seçilen 35 eşiği mevcut test tahminlerine uygulandı: TP=11, FP=4, FN=8, TN=4; precision %73,3, recall %57,9, F1 %64,7. Test bölümü önceki turda eşik taraması için incelendiği için bu, tam kör test sonucu değildir; JSON ve raporda uyarı açıkça tutuldu.
- Streamlit arayüzüne Roundabout-TAU risk benchmark paneli eklendi. Panel varsayılan 60 eşiğini train kalibrasyon eşiğiyle karşılaştırıyor; klip/olay penceresi kapsamını, 5-kare örneklemeyi ve test bölümünün önce incelenmiş olduğunu belirtiyor. Tam JSON `risk_evaluation.json`, train çıktısı `risk_calibration.json`, okunabilir özet `RESULTS.md` içinde.
- Bu alt adım genel ilerlemeyi yaklaşık **%94**'e taşıdı. Risk yakalama ve yanlış alarm performansı hâlâ proje açısından yeterli değil. Sonraki iş eşik aralığını 35'in altına genişletmeden önce olumsuz/pozitif örnek adaylarını görsel olarak incelemek, sonra daha geniş bir bağımsız sabit-kamera test setiyle yeniden doğrulamaktır.

### 2026-12-08 — Risk adayına zamansal süreklilik koşulu ekleme

- İlk kalibrasyon F1'i tarama aralığının alt sınırında verdiği için train örneğinde puan aralığını 5–100'e genişlettim. Tek kare risk puanı sıçramaları görsel gürültüye hassas olduğundan `estimate_approach_risks` artık aynı nesne çiftini 0,5 saniyede en az 3 kare görmeden raporlamıyor. Kısa, tek-karelik iz kesintilerinin alarm üretmesini önlemeyi amaçlıyor.
- Güncel algoritmayla 40 train kalibrasyon klibi ve 27 test klibi yeniden RTX 2050'de çalıştırıldı. Train'de en iyi taranan eşik 30: TP=8, FP=13, FN=12, TN=7; precision %38,1, recall %40, F1 %39,0. Testte aynı eşikte TP=8, FP=2, FN=11, TN=6; precision %80, recall %42,1, F1 %55,2. Test seti geçmiş turda taranmış olduğundan bu sonuç tam bağımsız değerlendirme değildir.
- Varsayılan eşik 60 testte F1'i %25'ten %26,1'e taşıdı; küçük fark. Eşik 30 train sonuçlarından seçildi ve uygulama kaydırıcısının minimumu 35'ten 30'a indirildi; varsayılan 60 olarak kaldı. Train F1 düşük olduğundan bu kalibrasyon güvenilir risk tahmini anlamına gelmiyor; yanlış alarm ve kaçırma sorunları sürüyor.
- Streamlit uygulamasında risk benchmark paneli güncel test F1/precision/recall değerlerini ve train'den seçilen eşiği gösteriyor. `AppTest` hatasız çalıştı, panel bulundu; `py_compile` ve `git diff --check` başarılı. Güncel test/train raporlarına süreklilik koşulu eklendi.
- Genel ilerleme yaklaşık **%95** oldu. Sonraki odak risk çiftlerini sahne kareleri üzerinde inceleyip puan hesabını sabit kamera perspektifine göre geliştirmek; farklı ve bağımsız bir test seti olmadan bu metrikleri son başarı diye sunmamak.

### 2026-12-08 — Risk hatalarını kare düzeyinde inceleme ve geometri denemesini geri alma

- Train ölçümünde eşik 30 altında yanlış alarm veren normal klipleri (`N-Gray-96TH-C2-Day-Cloudy_201-721.mp4`, `N-Keystone-116TH-C2-Night_4551-4822.mp4`) ve olay penceresinde risk adayı çıkmayan C klibini (`Car-Rndbt-Smoky-Rangeline-2022.mp4`) seçtim. Kaynak kareleri ve uygulamanın tüm filtrelerinden sonraki kutuları gözden geçirdim. Gündüz kavşağında kalan kutular gerçek araçlar ve normal akışta birbirine yaklaşıyor. Gece normal klibinde de oto #13 ve #24 için aday, eğrisel kavşak hareketinin kısa düz çizgi kestirimiyle uzatılmasına duyarlı görünüyor. Gece olay klibinde ham tespitlerde düşük güvenli lamba/levha kutuları olsa da filtre sonrası risk adayı kalmıyor.
- Kutu merkezlerini aracın alt-orta noktasına çevirmek sabit kamera yol zeminine daha yakın bir ölçüm olabilir diye denedim. Ancak tekrar ölçümde train F1 eşik30'da %35,9'a geriledi; test F1 eşik60'da %10, eşik30'da %50 oldu. Önceki kutu merkezi sürümü testte sırasıyla %26,1 ve %55,2 vermişti. Bu yüzden alt-orta nokta değişikliğini geri aldım ve merkez-tabanlı risk geometri kodunu korudum.
- Güncel `risk_calibration.json` ve `risk_evaluation.json` merkez-tabanlı geometri + üç kare/0,5 sn süreklilik filtresiyle tekrar üretildi. Eğitimden seçilmiş eşik30'un test F1'i %55,2; varsayılan60 test F1'i %26,1. Bunlar klip/olay penceresi ölçütleridir; test split daha önce incelendiğinden bağımsız final başarı ölçümü değildir.
- Kod derleme kontrolü, Streamlit `AppTest` ve `git diff --check` başarılı. Alt-orta geometri denemesi geri alındı; mevcut risk eşiği slider alt sınırı 30, varsayılan 60. Günlük ilerleme yaklaşık **%95** kaldı; bu hata incelemesi yeni bir başarı ölçütünü kapatmadı. Sıradaki geliştirme düşük ışıkta yanlış nesne kutularını azaltmak veya perspektife göre ölçek normalize eden bir risk ölçüsü tasarlamaktır; her değişiklik train ve testte yeniden kıyaslanmalı.

### 2026-12-08 — Eğrisel hareket tahminini doğrusal yöntemle kıyaslama

- Dönel kavşaklarda sabit doğrusal hız varsayımını sınamak için isteğe bağlı sabit dönüş hızı tahmini ekledim. Geçmişteki ardışık izlerden açısal hız çıkarılıyor; sonraki 3 saniyedeki iki nesne yolu örneklenerek en yakın mesafe bulunuyor. Üretim varsayılanı doğrusal kaldı.
- YOLO26s/ByteTrack ve aynı 20C+20A train kalibrasyon klibi ile 27 test klibi RTX 2050'de aynı örnekleme/filtre ayarlarıyla iki modelde çalıştırıldı. Eşik30 train F1: doğrusal %39,0; sabit dönüş %36,4. Eşik30 test F1 ikisinde de %55,2. Varsayılan60 test F1: doğrusal %26,1; sabit dönüş %18,2. Sabit dönüş yaklaşımı ölçülebilir iyileşme vermedi, bu nedenle uygulama akışında etkinleştirilmedi.
- Tam karşılaştırmalar `risk_calibration_constant_turn.json` ve `risk_evaluation_constant_turn.json` içine yazıldı; `RESULTS.md` özetlendi. Test bölümü daha önce incelendiği için yeniden ölçüm bağımsız final sonucu değildir. Sözdizimi ve rapor üretimi kontrol edildi; toplam ilerleme **%95** kaldı.

### 2026-12-08 — Trafik risk akışında YOLO26s ve RT-DETR-L kıyaslama

- Model karşılaştırmasını genel COCO mAP ölçüsünün yanına trafik videosuna özgü risk akışı ölçümüyle genişlettim. Kalibrasyon betiği artık mevcut `yolo26s.pt` veya `rtdetr-l.pt` ağırlığını seçebilir; ikisi aynı ByteTrack/post-process ayarlarında, aynı sabit seed ile seçilmiş 20 C + 20 A resmi train klibinde ve her 5. karede çalıştırıldı. Yeni paket kurulmadı; mevcut `.venv`, model ağırlıkları ve RTX 2050 kullanıldı.
- YOLO26s train'de en iyi eşik 30 ile TP=8, FP=13, FN=12, TN=7; precision %38,1, recall %40,0, F1 %39,0 verdi. 3.758 örnek kare 173 saniyede (21,7 kare/sn) işlendi. RT-DETR-L kendi train'de en iyi eşiği 80'de TP=6, FP=13, FN=14, TN=7; precision %31,6, recall %30,0, F1 %30,8 verdi. Aynı 3.758 örnek kare 751 saniyede (5,0 kare/sn) işlendi; YOLO26s yaklaşık 4,3 kat hızlıydı.
- Bu kıyas RT-DETR-L'in aynı train örneğinde daha düşük olay-penceresi F1'i ve hızı nedeniyle test splitinde çalıştırılmasını gerektirecek bir üstünlük göstermedi. Mevcut web uygulamasının üretim modeli değiştirilmedi. Ölçüm tespit mAP'i veya nesne-çifti risk metriği değildir; olay penceresi etiketlerini kullanır ve train kalibrasyon kıyasıdır.
- Tam makine çıktısı `data/evaluation/roundabout_tau/traffic_model_comparison.json` ve RT-DETR-L kalibrasyonu `risk_calibration_rtdetr-l.json` içine; okunabilir sonuçlar `RESULTS.md` içine yazıldı. Genel ilerleme yaklaşık **%96** oldu. Kalan işler arasında HOTA/IDF1, daha geniş sınıf/sahne değerlendirmesi, nesne-çifti anotasyonlu ve bağımsız risk testi, kamera perspektif kalibrasyonu ve son web raporu düzenlemeleri var.

### 2026-12-08 — Web uygulamasında dedektör seçimi

- Video analiz ekranına YOLO26s/RT-DETR-L seçici eklendi; ilk kare tespiti, tam video takip akışı ve indirilebilir rapor artık seçilen modeli kullanıyor. Raporun `analiz.model` alanı da seçime göre yazılıyor. Model değiştiğinde önceki modelin analiz sonuçları temizleniyor; elle risk etiketleri video ve model ağırlığına göre ayrı dosyada tutuluyor. Eski sürümde yalnızca video hash'iyle saklanan YOLO risk etiketleri de geriye dönük yükleniyor.
- Kurulum yapmadım. Mevcut `.venv` içinde Ultralytics'in hem `YOLO.track` hem `RTDETR.track` API'si bulunduğunu kontrol ettim. Streamlit `AppTest` ile seçim kutusunun RT-DETR-L'e geçişini denedim; hata oluşmadı. Gerçek kavşak örneğinin ilk 1280×720 karesinde RT-DETR-L takip çağrısı başarılı oldu ve 27 kutu döndürdü. Bu kısıtlı komut oturumunda CUDA görünmediğinden bu tek-kare kontrolü CPU üzerinde çalıştı; uygulama GPU görünürse otomatik GPU seçer. Tam bir videoyu RT-DETR-L ile işlemek ayrıca uzun süreceğinden henüz yapılmadı.
- Kullanım açıklaması README'ye eklendi. Sözdizimi ve `git diff --check` temiz; genel ilerleme yaklaşık **%97** oldu. Sonraki iş, model seçimini kısa bir gerçek video üzerinde tam arayüz akışında karşılaştırmak; ardından HOTA/IDF1, bağımsız risk etiketi ve kamera kalibrasyonu gibi kalan ölçütleri ilerletmek.

### 2026-12-08 — NVIDIA GPU erişimini zorunlu kılma

- `.venv` içinde CUDA destekli PyTorch zaten mevcut (`torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`); paket kurulumu gerekmedi. Kısıtlı Codex komutunda `/dev/nvidia*` aygıtları görünmedi, `nvidia-smi` erişemedi ve `torch.cuda.is_available()` False döndü. Onaylı normal makine bağlamında NVIDIA sürücüsü 580.178.04, CUDA 13.0, GeForce RTX 2050 ve `torch.cuda.is_available() == True` doğrulandı.
- `app.py` artık ilk-kare ve tüm-video analizinden önce CUDA aygıtını başlatmayı zorunlu kılıyor. CUDA kullanılamazsa CPU fallback yapılmıyor; arayüz uyarı gösterip analiz düğmelerini devre dışı bırakıyor. Başarılı analiz raporunda işlem donanımı GPU adı olarak yazılıyor.
- README'ye GPU erişim kontrolü eklendi. Bu değişiklik kurulum değil, mevcut CUDA kurulumunu kullanma düzeltmesidir. Kısa gerçek trafik videosunun tam arayüz analizi aşağıdaki model kıyas turunda RTX 2050 ile doğrulandı.

### 2026-12-08 — Zorunlu GPU doğrulaması ve iki modelin takip pilotu

- `nvidia-smi` ve proje `.venv` kontrolü, yetkili makine bağlamında RTX 2050 / CUDA 13.0 erişimini doğruladı. Kısıtlı Codex kabuğunda NVIDIA aygıt düğümleri görünmediği için oradaki önceki tek-kare denemesi CPU'da çalışmıştı; kullanıcı uygulamasının normal terminalinden yaptığı GPU analizini bu kısıt temsil etmiyordu.
- Tam Streamlit analiz akışında aynı 8 saniyelik, 1280×720 kavşak örneğinin 251 karesi iki modelle GPU'da işlendi: YOLO26s 12,07 sn / 20,79 kare-sn; RT-DETR-L 51,56 sn / 4,87 kare-sn. İki koşuda da raporlanan işlem aygıtı NVIDIA GeForce RTX 2050 oldu, uygulama hatası çıkmadı.
- Aynı 9 elle etiketlenmiş motosiklet karesinde, IoU 0,50 ile YOLO26s IDF1=1,0000 (IDTP=9, IDFP=0, IDFN=0); RT-DETR-L IDF1=0,3077 (IDTP=4, IDFP=13, IDFN=5) verdi. Bu tek sınıf/tek sahne/9 karelik seçilmiş pilot RT-DETR-L'in fazla moto kutularını görsel inceleme ihtiyacını gösterir, genellenebilir model sıralaması değildir. Ayrı JSON'lar ve sınırlama `data/evaluation/traffic_video3_tracking/README.md` içine kaydedildi.
- Örnek tahminlerini model adına göre ayrı kaydettim; YOLO referansı `predictions.json` olarak yenilendi, RT-DETR-L `predictions_rtdetr-l.json` içinde. HOTA ve daha fazla video/sınıf için takip yer-gerçeği hâlâ gereklidir. Yeni paket kurulmadı.

### 2026-12-08 — RT-DETR-L takibini ikinci gerçek sahnede ölçme

- 31 saniyelik yoğun kavşak örneğinin 938 karesi tam Streamlit hattında RTX 2050 ile RT-DETR-L kullanılarak işlendi. Uçtan uca hız 4,62 kare/sn; YOLO26s'in aynı klipteki 16,05 kare/sn çalıştırmasından belirgin biçimde düşük. Tahminler `traffic_video4_tracking/predictions_rtdetr-l.json` adıyla YOLO tahminlerinden ayrı saklandı.
- Aynı sekiz elle etiketli motosiklet karesinde YOLO26s IDF1=0,8750 (7 TP, 1 FP, 1 FN), RT-DETR-L IDF1=0,4828 (7 TP, 14 FP, 1 FN) oldu. Bu tek motosiklet/tek kamera ve seçilmiş kare pilotudur; genellenebilir sonuç değildir.
- İlk sahnedeki 9 kareyi yalnızca güven eşiği kalibrasyonu için kullanıp RT-DETR-L eşiğini 0,20'ye seçtim (IDF1 0,3077→0,3200); ikinci sahnede bu eşik IDF1'i değiştirmedi (0,4828). Eşik 0,50 ikinci sahnede 0,6667 verdi ama ilk sahnedeki tüm gerçek eşleşmeleri sildi. Güven puanını değiştirerek aktarılabilir bir iyileşme bulunmadığından app ayarını değiştirmedim. Ham tarama `tracking_model_comparison.json` içinde.
- Streamlit'teki model karşılaştırma paneline bu iki gerçek video için IDF1 ve tam analiz hızları eklendi. Genel ilerleme yaklaşık **%98** kaldı; bu pilot daha geniş takip değerlendirme ölçütlerini kapatmıyor. Sonraki adım RT-DETR-L'in fazladan motosiklet kutularını seçilmiş karelerde görsel incelemek veya geniş IDF1/HOTA anotasyonuna geçmek.

### 2026-12-08 — Sınıf-özel trafik dedektör pilotunu web raporuna ekleme

- Gereksinimlerdeki model karşılaştırmasını uygulama içinde görünür kılmak için mevcut beş sınıf-özel kırpım/10 nesne ölçüsünü ayrı bir pilot tablosu olarak ekledim. YOLO26s ve RT-DETR-L için sınıf başına AP@50 ile güven 0,25'te precision/recall/F1 gösterilir.
- COCO val ölçümü, trafik videosundaki sınıf-özel pilot ve motosiklet takip IDF1 tablosu üç ayrı kapsam olarak ekranda tutuluyor. Beş kesitin her birinde tüm sınıflar etiketli olmadığından trafik mAP'iymiş gibi birleştirilmiyor; README'deki eski “yalnız car/bus etiketli” ifadesi de doğru kapsamla güncellendi.
- AppTest'te üç model karşılaştırma paneli göründü ve uygulama istisnası oluşmadı; kısıtlı test oturumunda GPU uyarısının çıkması beklenen davranış. Derleme ve `git diff --check` başarılı. Bu ek ölçüm mevcut 10 kutulu kolay/özel seçilmiş kümenin sınırlarını değiştirmedi; genel ilerleme yaklaşık **%98** kaldı.

### 2026-12-08 — Trafik mAP anotasyon kapsamını denetleme

- Mevcut beş küçük trafik kırpımında YOLO26s ve RT-DETR-L için tüm beş hedef sınıfı GPU'da 0,25 güven eşiğinde çıkardım ve kutuları görsel olarak karşılaştırdım. Yaya kesitinde otomobil, kamyon kesitinde ise birden fazla otomobil de görünüyor; önceki yer-gerçeği bu sınıfları dışarıda bırakmıştı. Bu nedenle mevcut per-class AP sonuçlarını ortak mAP saymak doğru değil.
- 11 ortak tam-kare örnekli `traffic_video4_common` manifesti var ama tüm sınıfları kapsayan manuel etiketleri yok; ilk kare gibi yoğun sahnelerde çok sayıda araç bulunuyor. YOLO/RT-DETR önerileri manuel onaylanmadan etiket yerine kullanılamaz. Bu turda otomatik önerileri yer-gerçeğine çevirmedim.
- Sınıf-özel web paneli pilot sınırlamasını açıkça gösteriyor; ortak ve temsili trafik mAP'i hâlâ tüm seçilmiş karelerin eksiksiz manuel etiketlenmesini gerektiriyor. Yüzdeyi **%98**'de tuttum; metrik kapsamını genişletecek yer-gerçeği bu adımda tamamlanmadı.
- Aynı denetimin yorumu `traffic_video4_sample/README.md` içine eklendi: hedef-dışı sınıflar sınıf-özel AP ölçümüne katılmıyor, motosiklet sürücüsü tek motosiklet kutusu olarak ele alınıyor ve yeni ortak mAP için tüm sınıflar aynı karelerde etiketlenmeli. Yeni paket kurulmadı.

### 2026-12-08 — Ortak otomobil+otobüs trafik mAP@50

- Mevcut GPU değerlendirme betiğini RTX 2050'de yeniden çalıştırdım. Aynı iki gerçek trafik kesitindeki (00:15, 00:28) 4 otomobil ve 2 otobüste YOLO26s ve RT-DETR-L'in AP@50 değerleri ayrı ayrı 1,00; bu iki sınıfın ortak mAP@50 değeri her modelde **1,00** oldu.
- Bu, aynı görüntü kapsamına sahip gerçek-trafik iki-sınıf metriğidir; yalnızca 6 kolay/ön plandaki nesneyi kapsar ve beş hedef sınıflı proje mAP'i değildir. Sonucu uygulamadaki sınıf-özel pilot paneline iki-sınıf ortak ölçüm olarak ekledim; diğer sınıfların farklı kesitlerdeki ölçümlerini ortak mAP diye birleştirmedim.
- Sözdizimi kontrolü ve `git diff --check` başarılı oldu. AppTest her iki modelin ortak mAP@50 değerini **1,00** olarak gösterdi; uygulama istisnası çıkmadı. Yeni paket kurulmadı. Bu, ölçüm/karşılaştırma parçasındaki bir puanlık yerel trafik dedektör alt kriterini kapattı ve genel ilerleme tahminini yaklaşık **%99**'a taşıdı. Bu puan beş-sınıf veya genellenebilir mAP anlamına gelmez; bu daha geniş doğrulama hâlâ açık.

### 2026-12-08 — Risk eşiğini kalibrasyondan ayrı train holdout'unda doğrulama

- Değerlendirme planında resmi validation split'i olmadığından train'den ikinci sabit örnek oluşturdum. Hazırlama betiğine önceki manifesti dışlama seçeneği, ölçüm betiğine de ayrı `validation` modu eklendi. Kalibrasyon ve holdout manifestleri 40'ar klip içeriyor; ortak klip **0**, eksik video **0**. Örnek video OpenCV ile açıldı. Yeni grup 40 klip / yaklaşık 619 MB; yalnız seçilen klipler indirildi, 7,1 GB arşivin tamamı değil. Paket kurulmadı.
- YOLO26s + ByteTrack + uygulama sonrası filtreler, RTX 2050'de 4.672 örnek kareyi 205,69 saniyede işledi. Kalibrasyonda seçilmiş eşik 30 değiştirilmeden doğrulama grubunda TP=5, FP=11, FN=15, TN=9; precision **%31,3**, recall **%25,0**, F1 **%27,8** oldu. Varsayılan 60'da F1 **%30,8**, recall **%20,0**. Bu nedenle kalibrasyon eşiği yeni örneğe iyi aktarılmadı; yeni gruptan eşik seçip performansı olduğundan iyi göstermedim ve uygulama varsayılanını değiştirmedim.
- Streamlit risk paneline bağımsız train holdout sonuçları eklendi ve eşik taramasıyla resmi test satırlarından ayrıldı. Makine sonucu `data/evaluation/roundabout_tau/risk_validation.json`, yorum ve metrikler `data/evaluation/roundabout_tau/RESULTS.md`, seçim/çalıştırma adımları aynı klasörün README'sinde. Bu doğrulama uygulama akışını ilerletti, ancak risk başarım kriteri hâlâ karşılanmadı; o tarihteki toplam yaklaşık %99 tahmini sonraki kabul denetiminde fazla iyimser bulundu. Sonraki ana iş, risk skorunun görüntü koordinatındaki yakınlık varsayımını ve bu holdout'taki kaçırma/yanlış alarm örneklerini iyileştirip yeni, ayrı veride tekrar ölçmek.

### 2026-12-08 — Kısa olay klipleri için uyarlamalı zaman örneklemesi

- Holdout'ta pek çok kısa C klibinin stride 5 ile yetersiz kareye düştüğü görüldü. Ölçüm aracına kaynak klip süresine göre stride 1/2/5 ekledim; 15 saniyeye kadar her kare, 15–60 saniye arasında her ikinci kare, daha uzun kliplerde her beşinci kare işleniyor. FPS, seçilen stride ile zaman ölçeğine çevriliyor. Mevcut sabit örnekleme çıktıları korunup yeni çıktılar `_adaptive.json` adıyla ayrı yazıldı.
- Aynı uyarlamalı ayarla train kalibrasyon grubu RTX 2050'de 9.739 kare / 435,4 sn, ayrık holdout 10.902 kare / 486,6 sn çalıştı. Train'de seçilen eşik 40: TP=17, FP=18, FN=3, TN=2; precision %48,6, recall %85, F1 %61,8. Bu eşik ayrı holdout'ta TP=13, FP=17, FN=7, TN=3; precision %43,3, recall %65, F1 %52 oldu. Uygulamanın varsayılan karar eşiği 60'ta holdout F1 %27,0 / recall %25; isteğe bağlı 30 karar eşiğinde F1 %57,7 / recall %75 verdi. Holdout'a bakarak uygulama varsayılanını değiştirmedim. Normal kliplerin 17/20'sindeki alarm oranı, risk skorunun güvenilir tehlike kararı olmadığını gösteriyor.
- Üç yüksek puanlı normal klibi kutulu karelerle gözden geçirdim: birinde otobüs/otomobil kutuları iç içeydi, diğer ikisinde olağan kavşak giriş trafiği 2B yakınlaşma gibi puanlandı. Bu, görüntü düzlemi merkezlerinin yol geometrisini yeterince temsil etmediğini doğruluyor; nesne-çifti etiketleri ve kamera/şerit kalibrasyonu olmadan eşiği değiştirmek güvenilir düzeltme olmaz. Örnek sahne incelemesi `RESULTS.md`'ye yazıldı.
- Değerlendirme betiğine kipi, raporlara stride bilgisi, Streamlit paneline adaptif holdout ve arayüz eşiği satırları eklendi. `RESULTS.md`, değerlendirme README'si ve bu günlük güncellendi. Sözdizimi/stride kontrolü ve `git diff --check` başarılı; AppTest'te panel ve bağımsız doğrulama metriği göründü, uygulama istisnası olmadı. Paket kurulmadı. O gün için kullanılan %99 tahmini, kabul kontrolünde fazla iyimser bulundu; güncel ağırlıklı tahmin yaklaşık **%90**. Sonraki adım risk yanlış alarmlarını sahne üzerinde inceleyip yakınlaşma kuralını iyileştirmek, sonra yeni holdout'ta tekrar ölçmektir.

### 2026-12-08 — Risk ölçümünün son adlandırma ve görsel hata kontrolü

- Uygulamadaki 30 puanın aday üretme alt sınırı, 60 puanın varsayılan karar eşiği olduğunu doğruladım. Sonuç paneli artık train'de seçilen 40, varsayılan 60 ve isteğe bağlı 30 karar eşiklerini ayırıyor; 30'u varsayılan olarak adlandırmıyor.
- Risk doğrulama JSON'larında split alanını “resmi validation” yerine “resmi train içinden ayrık proje holdout'u” olarak düzelttim. Üç yüksek puanlı normal klibin kutulu karelerini görsel olarak kontrol ettim; sıradan kavşak araç dizileri ve iç içe kutular modelde tehlike adayı doğurabiliyor. Hata örnekleri ve kamera geometrisi kalibrasyonu ihtiyacı `RESULTS.md` içinde.
- `py_compile`, `git diff --check` ve Streamlit AppTest başarılı; panelde 60 varsayılanı ve 40 kalibrasyon satırı göründü. Ölçüm verileri değişmedi; bu kabul denetiminde genel ilerleme yaklaşık **%90** olarak yeniden hesaplandı ve risk doğruluğu hâlâ açık kabul ölçütüdür.

### 2026-12-08 — Risk hız regresyonu ve çok bölgeli yol düzlemi kalibrasyonu

- Aynı 40 kliplik train kalibrasyonu ve ayrık 40 kliplik holdout'ta 0,1–0,6 sn iz penceresi üzerinde doğrusal hız regresyonunu temel eşleştirme yöntemiyle karşılaştırdım. Regresyon train'de F1 %60,0 ile temel yöntemin %61,8 sonucunu geçmedi. Train'de seçilen 45 eşiği holdout'ta TP=11, FP=13, FN=9, TN=7; precision %45,8, recall %55,0 ve F1 %50,0 verdi. Temel yöntemin train'de seçilmiş 40 eşiği aynı holdout'ta F1 %52,0 / recall %65,0 verdi. Regresyon seçeneği yalnız ölçüm kodunda duruyor; web uygulamasının varsayılanı değiştirilmedi.
- Risk hesabına video başına, isteğe bağlı 1–4 bağımsız yol bölgesi eklendi. Her bölge için uzak-sol, uzak-sağ, yakın-sağ ve yakın-sol noktaları ile sol-sağ genişliği ve uzak-yakın uzunluğu giriliyor. Hesap yalnız ilgili dörtgen içindeki alt-orta temas noktalarını yaklaşık metre koordinatına taşır ve risk analizi dışında kullanılmaz; geçiş sayımı/şerit yoğunluğunu kalibre etmez. Bölgeler ayrı orijin kullandığından farklı bölgelerdeki iz çiftleri karşılaştırılmıyor; takip ID'si ilk girdiği kalibrasyon bölgesinde tutuluyor. Yol düzlemi varsayımı ve kavşak/eğri yol sınırları UI/README'de açıklandı.
- İki bitişik olmayan sentetik bölgeyle risk akışını doğruladım: aynı bölgedeki yaklaşan çift puanlandı, ayrı koordinat bölgelerindeki iz çifti eşleştirilmedi. Dönüşüm dışına taşan/sonlu olmayan noktalar risk hesabından atılıyor. Streamlit AppTest'te 2 bölgeli arayüzde 8 nokta alanı, 4 bölgeli arayüzde ise geçerli kalibrasyon bildirimi çıktı; ikisinde de istisna oluşmadı. Sol-sağ genişlik ve uzak-yakın uzunluk alanlarının açıklaması da koordinat sırasına uygun hale getirildi. `py_compile` ve `git diff --check` geçti. Bunlar gerçek kamera kalibrasyonu veya risk iyileşmesi kanıtı sayılmaz.
- `traffic_video3.mp4` ve `traffic_video4.mp4` ilk karelerini ayrıca görsel olarak inceledim. `traffic_video3` kıvrımlı kavşak ve birden fazla hareket yönü içeriyor; kısa düz yol kolları ayrı bölgelere alınsa da dönüşlü kısımlar tek homografi varsayımına uymaz. `traffic_video4` refüjle ayrılmış iki yönlü çok şeritli bir arter; her yön ayrı seçilmeli ve yol ölçüleri doğrulanmadan yaklaşık metre ölçeği performans kanıtı olarak kullanılmamalı.
- Risk regressyonu sonuçları `data/evaluation/roundabout_tau/RESULTS.md` ve iki JSON çıktısında; kullanım notu değerlendirme README'sinde. Kalibrasyon sınırları bu `README.md` dosyasına ve bu günlüğe işlendi. Yeni paket kurulmadı. Genel ilerleme yaklaşık **%90** kaldı; risk başarımı ve kamera/şerit kalibrasyonu kabul kriterleri hâlâ açıktır.

### 2026-12-08 — İki bölgeli risk kalibrasyonunu gerçek trafik videosunda tanılama

- İlk risk raporundaki 20 satırlık ekran sınırının toplam aday sayısı gibi okunabileceğini fark ettim. Tanılama ölçümünde `limit=10000` kullandım; aynı uygulama sonrası 938 takip karesi piksel uzayında ve iki ayrı yol bölgesinde karşılaştırıldı.
- NVIDIA GeForce RTX 2050/CUDA 13.0 ile tam analiz hattı çalıştı: 938 kare, 18,268 uçtan uca kare/sn (yaklaşık 51,35 sn). Eşik 30'da süreklilik koşulunu geçen iz çifti özetleri piksel uzayında **307**, yaklaşık kalibre bölgelerde **65** çıktı. Aday listeleri kutulu örneklerle görsel olarak incelendi.
- Aday sayısı yaklaşık %79 düştü; fakat ROI dışı izlerin ve bölgeler arası çiftlerin elenmesi sonucu da değiştirdi. Bu nedenle yanlış alarm azaldı veya precision arttı denemez. Manuel ölçülmüş yol genişliği/uzunluğu ve aynı videoda tehlikeli-tehlikesiz iz çifti etiketleri yok; bu tanılama %100 kabul kriterini kapatmıyor.
- Yeniden üretim kodu `scripts/evaluate_traffic_video4_calibration_diagnostic.py`, yaklaşık bölgeler `data/evaluation/traffic_video4_calibration_zones.json`, makine çıktısı `data/evaluation/traffic_video4_calibrated_risk_diagnostic.json`, komut ve sınırlar `data/evaluation/traffic_video4_calibrated_risk_diagnostic.md` içinde. Yeni paket kurulmadı. GPU normal kısıtlı kabukta görünmedi; yetkili GPU oturumunda NVIDIA sürücüsü ve CUDA erişimi doğrulanıp script CPU'ya düşmeden tamamlandı.


### 2026-12-16 — İki uçlu eğik geçiş çizgisi

- Kavşak videosunda tek yatay sayım çizgisinin kesişen akışları aynı yerde kestiğini gördüm; bu klip sayım doğruluğu ölçümü için uygun değil. Arayüze A/B uç koordinatlarını ilk kare üzerinde önizleyerek ayarlama seçeneği eklendi. Özel çizgi sonlu doğru parçası olarak kesişim hesabına giriyor; eksi/artı yönü A→B doğrultusuna göre adlandırılıyor. Sol/sağ renkli alt bölümler mevcut dikey ayırıcıyla korunuyor.
- Sayım çizgisi koordinatları, çizgi türü, yön tanımı ve ayırıcı yüzdesi analizle birlikte JSON raporuna yazılıyor. README’ye kullanıcı adımları ve sınırlama eklendi.
- 5 sentetik kesişim kontrolü geçti (iki yön, çizgi uzantısı dışı, paralel ve çizgi üzerinde hareket); Streamlit AppTest’te özel ayar açıldı, dört koordinat alanı göründü ve istisna oluşmadı. Derleme ve `git diff --check` de temiz.
- `traffic_video3.mp4` tam hattı RTX 2050 üzerinde 251 karede 18,57 uçtan uca kare/sn çalıştı; seçilen A=(180,440), B=(1080,500) çizgisinde 2 otomobil geçişi bulundu. Başlangıçta bu kısa klipte referans etiketi yoktu; sonrasında kaynak görüntü kutusuz incelendi ve iki olası geçişin komşu kareleri elle doğrulandı. Sınırlı audit tahminle 2/2 eşleşti; seyrek örnekleme ve kör olmayan olay incelemesi yüzünden bu genel doğruluk kanıtı değildir. Makine tahminleri `data/evaluation/traffic_video3_custom_count_line_diagnostic.json`, görsel audit `data/evaluation/traffic_video3_count_line_manual_audit.json` içindedir. Paket kurulmadı.
- Genel ilerleme yaklaşık **%90** kaldı: sayım konfigürasyonu kullanılabilir hale geldi, ancak etiketli geçiş ölçümü ve yol/şerit kalibrasyonu kabul koşulları kapanmadı.

- Görsel audit yeniden üretimi `scripts/evaluate_traffic_video3_count_line_audit.py` ile yapıldı. Betik iki elle gözlenen olayı sınıf, yön ve kare aralığıyla eşleştirdi; 2 tahmin, 2 görsel olay, 2 eşleşme ve sıfır eşleşmeyen olay çıktı. Ölçüm kapsamı dar tutuldu ve `%100 kabul` satırı açık kaldı.

### 2026-12-16 — Beş sınıf trafik mAP'inde eksik etiket koruması

- Ortak gerçek trafik kümesinde 11 tam kare bulundu; ancak bu karelerin beş sınıf için tamamlanmış insan etiketleri yok. Daha önceki 5 küçük kırpım farklı sınıf kapsamları kullanıyor ve diğer sınıflardaki nesneler etiketlenmemiş. Bu nedenle o AP sonuçları beş sınıflı ortak mAP diye sunulamaz.
- `scripts/evaluate_traffic_video4_common.py` eklendi. Betik aynı 11 görüntüde bütün beş sınıfı, her kare için tamamlanmış insan incelemesini ve sınıf başına en az bir GT nesnesini zorunlu kılar; eksik/kısmi etiketle skor üretmez. Geçerli etiketlerle IoU 0,50 AP@50 ve güven 0,25 precision/recall/F1 hesaplar; yalnız RTX CUDA GPU'yu kullanır ve model ağırlıklarını otomatik indirmez.
- `annotation_review.json` şu an bilinçli olarak tamamlanmamış; her kare `fully_annotated=false`. Bu yüzden henüz güvenilir ortak beş sınıf mAP sonucu yok. Veri kümesi README'sine sınıf ID'leri, YOLO etiket biçimi, motosiklet+sürücü birleştirme kuralı ve iki çalıştırma komutu eklendi.
- Ağırlık dosyalarının ikisi de yerelde bulundu; yeni paket veya veri indirilmedi. Bu adım ölçüm altyapısındaki yanıltıcı/eksik anotasyon riskini giderdi, fakat eksiksiz etiket ve model çıktısı kriterini kapatmadı. Genel ilerleme **%90** olarak korundu. Açık büyük kabul maddeleri: beş sınıf trafik ortak mAP için tüm karelerin insan etiketlemesi; farklı sahne ve nesnelerde IDF1/HOTA; tehlikeli olay precision/recall/F1 için bağımsız tam etiketli risk örneklemi; doğrulanmış kamera/yol ölçeği. Bu maddeler kanıtlanmadan %100 ilan edilmeyecek.

### 2026-12-16 — Takip pilotlarına HOTA ölçüsü ekleme

- Mevcut takip anotasyonları iki gerçek videoda yalnızca seçilmiş 8–9 motosiklet karesini kapsıyordu; IDF1 vardı, HOTA henüz hesaplanmamıştı. `evaluate_tracking_sample.py` aracına HOTA, DetA ve AssA eklendi. HOTA 0,05–0,95 IoU eşiklerinde hesaplanıp ortalandı; her eşikte eşleşme yalnız eşiği geçen kutular arasından seçilir. Yeni paket kurulmadı.
- Aynı etiketli kare ve kaydedilmiş YOLO26s/RT-DETR-L tahminlerinde sonuçlar: traffic_video3 IDF1 1,000/0,308 ve HOTA 0,757/0,282; traffic_video4 IDF1 0,875/0,483 ve HOTA 0,603/0,368. Sonuç JSON'ları güncellendi, iki takip README'sine yöntem ve kapsam sınırı yazıldı.
- Bu, HOTA kodunun ve iki küçük pilot ölçümünün eklenmesidir; anotasyonlar tek sınıf/tek iz ve seçilmiş karelerle sınırlı, ikinci değerlendirici kontrolü yok. Bu nedenle farklı nesne/sahneler için IDF1/HOTA kabul kriteri kapanmış sayılmıyor ve genel ilerleme **%90** olarak kaldı. Derleme, dört yeniden hesaplama ve `git diff --check` başarılı oldu.
- Web uygulamasındaki gerçek-trafik model/takip karşılaştırma tablosuna HOTA pilot sütunu eklendi; birleşik raporun başarı ölçütü açıklaması da pilot HOTA'yı ve kapsamını doğru belirtiyor. Bu değerler yalnızca ilgili kısa motosiklet örneklerine aittir.
- Bu AppTest eski `use_container_width` parametresine ait Streamlit uyarılarını gösterdi; uygulamadaki kullanımları güncel `width="stretch"` parametresine çevirdim. Son AppTest'te HOTA sütunu göründü ve uygulama istisnası oluşmadı; derleme ve `git diff --check` temiz.

### 2026-12-16 — Trafik mAP için yerel fareyle etiketleme aracı

- Ortak trafik karelerinin öneri önizlemelerini gözden geçirdim: YOLO26s 11 karede kare başına 55–72 kutu öneriyor ve motosiklet yalnız bir örnekte görünüyor. Bu yoğun sahnede önerileri topluca yer-gerçeği saymak eksik/yanlış etiket riski taşıyor; görüntüden bağımsız, elle çizilmiş etiket olmadan ölçüm açılmamalı.
- Harici paket gerektirmeyen `scripts/traffic_annotation_server.py` ve `scripts/traffic_annotation_ui.html` eklendi. Yerel sayfada kare seçme, yakınlaştırma, fareyle kutu çizme, sınıf seçme, silme/geri alma ve kaydetme bulunuyor. YOLO etiketleri ve kare başına insan inceleme onayı proje klasörüne yazılıyor; bütün kareler ve sınıf kapsamı tamamlanmadan ortak mAP işareti açılmıyor. Kullanım adımları iki README'ye eklendi.
- Etiket kaydetme/inceleme işleyicisini geçici dizindeki HTTP isteğiyle denedim (yalnız geçici dosyalar; beş sınıflı etiket ve tamamlanma bayrakları doğru yazıldı). İlk kısıtlı kabuk yerel sokete izin vermedi; sonra yalnızca `127.0.0.1` üzerinde açılan geçici sunucuyla GET arayüzü, durum JSON'u ve JPEG kare uçları başarıyla yanıtladı.
- İkinci gözden geçirmede etiketleme sayfasına kaydetmeden kare değiştirme uyarısı eklendi. Node.js sayfa JavaScript sözdizimini doğruladı; Chrome headless ilk kareyi, görüntüyü, etiket sınıfını ve kaydetme kontrollerini yükledi. Strict mAP doğrulayıcısı tamamlanmamış gerçek inceleme dosyasını beklenildiği gibi reddetti. `py_compile` ve `git diff --check` temiz.
- Gerçek etiketleme henüz yapılmadığından mAP tamamlanmadı, genel ilerleme **%90** kaldı.


### 2026-12-16 — Risk yanlış alarmlarının görsel kök neden incelemesi

- RTX 2050 üzerinde üç normal holdout klibini aynı YOLO26s/ByteTrack ve post-process hattıyla yeniden analiz edip yüksek risk adaylarının karelerini kutularla inceledim. Bir yüksek aday iki ayrı ama çok yakın takip eden aracı (bus + car) içeriyor; bir diğerinde araçlar döner kavşağın farklı yaklaşım kollarında. Normal trafikte kısa takip aralığı ve düz çizgisel 2B hareket kestirimi, yakınlaşmayı tehlike gibi puanlıyor.
- Altı klipte (3 normal + 3 C olay) kutu merkezini alt kenara taşıyan teşhis varyantı normal kliplerin üçünde de alarmı kaldırmadı; olay pencerelerinin üçünü de tuttu. Normal örneklerde en yüksek skorlar 87→96, 82→93, 68→65 oldu. Varsayılan geometriyi değiştirmedim.
- Kayıtlı train adaylarında skor/TTC/aralık oranı/devam-kare filtresi train F1'ini 0,618→0,636 çıkarsa da aynı train'de seçilen kural ayrık holdout F1'ini 0,520→0,419 düşürdü. Üretim filtresi eklenmedi. Sonuç ve sınırlamalar `roundabout_tau/RESULTS.md` içine işlendi; train-only eşik araması `scripts/search_risk_candidate_filters.py` ile, makine çıktısı `risk_candidate_filter_search.json` ile yeniden üretilebilir. Risk F1'in düşük kalmasının temel nedeni kamera/yol geometrisi ve nesne-çifti etiketinin eksikliği; bu turda eşik uydurup F1'i olduğundan iyi göstermedim.

### 2026-12-16 — Yüksek risk puanı sürekliliğini ölçme

- Risk fonksiyonuna yalnız değerlendirme betiğinin kullanacağı isteğe bağlı puan-serisi çıktısı eklendi; varsayılan uygulama çağrısı aynı risk aday listesini döndürür. Yeni betik bütün iz-çifti puanlarını RTX 2050 üzerinde 20 C + 20 A kalibrasyon klibinde zaman damgalarıyla kaydetti (`risk_score_persistence_train.json`, 4,5 MB).
- Mevcut üç-düşük-eşik-puan/0,5 sn kapısı korunurken aynı penceredeki yüksek eşik puanı sayısını 1/2/3/4/5/8/10/15 olarak taradım. Train'de en iyi eşik 40, yüksek-puan minimumu **1** oldu: TP=17, FP=18, FN=3, TN=2, F1=0,618. Minimum iki yüksek-puan kare F1'i 0,577'ye düşürdü; üç kare 0,542 verdi. Yani yüksek risk puanının ayrıca birkaç kare sürmesini istemek mevcut kalibrasyonda işe yaramadı; uygulamaya ek bir alarm gecikmesi koymadım.
- Eşik 40 / bir yüksek puan mevcut train doğrulamasındaki baz koşulla aynıdır; ayrı holdout'taki kayıtlı sonuç F1=0,520 idi. Train taraması daha iyi bir ayar üretmediği için yeni ayarla holdout'u yeniden çalıştırmadım. `py_compile` ve `git diff --check` başarılı; genel ilerleme **%90** kaldı.

### 2026-12-16 — Gerçek saat dilimlerinde yoğunluk ve saatlik risk aday grafiği

- Önceki “1 saat” yoğunluk seçeneği yalnızca video başlangıcından geçen ilk 60 dakikayı sayıyordu; duvar saatindeki 13:00–14:00 gibi dilimlere hizalanmıyordu. Kullanıcı artık bir saat seçiliyken kamera kaydının yerel başlangıç tarih/saatini isteğe bağlı girebilir. Yoğunluk video karelerinin saat başı sınırına göre bölünür, çizelgeye tarih/saat aralığı yazılır ve rapor zaman temelini saklar. Giriş yapılmazsa önceki geçen-video-süresi davranışı sürer.
- Olası yakınlaşma adayları için saatlik aday sayısı çubuk grafiği ve rapor özeti eklendi. Kayıt zamanı varsa yerel saate, yoksa video saatine göre gruplar. Grafik yalnızca uygulamanın en yüksek puanlı aday listesindeki satırları kapsar; doğrulanmış tehlikeli olay sayısı veya risk metriği olarak sunulmaz.
- Sentetik 6 karelik sınır testi, 11:59'dan 12:00'ye geçen saatlik yoğunluğu iki doğru dilime ayırdı. Sentetik risk adayları saat geçişinde doğru gruplandı; tarihsiz video-saat gruplaması da kontrol edildi. `py_compile` ve `git diff --check` başarılı. AppTest açılışında istisna yok; GPU erişimli oturumda RTX 2050 bulundu ve GPU yok uyarısı çıkmadı. Kısıtlı oturumda aynı uygulamanın GPU yokken analiz başlatmayı kapattığı doğrulandı. Paket kurulmadı.
- Risk puanı sürekliliği deneyinin rapor tablosu makine çıktısından yeniden doğrulandı; 4/5 yüksek kare eşik satırlarında taslak tablo hatası düzeltilerek F1 %46,2 / %35,3 yapıldı.
- Uygulama işlevleriyle bağımsız ölçüm kanıtlarını ayıran `KABUL_KONTROL_LISTESI.md` oluşturdum; açık mAP, IDF1/HOTA ve nesne-çifti risk etiketlerini tek tek belirttim ve README'den bağladım.
- Bu geliştirme saat dilimi raporlamasını ve görselleştirmeyi tamamladı; olay doğruluğu eksiklerini kapatmadı. Beş sınıflı trafik mAP için tam etiketler, daha geniş IDF1/HOTA yer-gerçeği anotasyonu ve bağımsız tehlikeli/tehlikesiz nesne-çifti etiketleri hâlâ gerekiyor. Genel kabul ilerlemesi yaklaşık **%91**; önceki %90 tahmini bir uygulama yeteneği eklendiği için güncellendi, metrikler tamamlandı anlamına gelmiyor.

### 2026-12-16 — MIO-TCD üzerinde tam beş sınıf trafik mAP@50

- Yerel projede MIO-TCD yoktu; kurulum yapmadan önce resmî sayfayı, CC BY-NC-SA 4.0 lisansını, 137.743 görüntü/11 sınıf bilgisini ve 3.739.303.424 bayt arşiv boyutunu kontrol ettim. Arşivin 172 GB boş alan içindeki aktarımı HTTP/2 hatasıyla %88'de kesilince mevcut byte noktasından devam ettirdim. Tamamlanan TAR 137.750 üyesiyle açıldı ve 110.000 train görüntüsü çıkarıldı. Resmî `gt_train.csv` içindeki 351.549 kutu satırı yerel notuyla saklandı; veri arşivleri ve GT CSV Git dışında bırakıldı.
- Resmî anotasyon kodunu inceledim: kutuların sağ-alt koordinatı dahil piksel biçiminde ve bazı geçerli 1 piksel kutular var. Değerlendirici bu durumla uyumlu hale getirildi. MIO truck alt türleri project `truck` sınıfına birleştirildi; küçük/belirsiz `motorized_vehicle` yalnızca araba/otobüs/kamyon tahminleri için resmî görmezden gelme bölgesi oldu. Projenin beş sınıfını içeren deterministik, görüntü-bazlı %20 holdout üretildi: 22.000 görüntü ve 46.614 otomobil, 13.429 kamyon, 2.119 otobüs, 1.399 yaya, 375 motosiklet kutusu.
- `scripts/evaluate_mio_tcd.py` iki yerel modeli aynı holdout'ta IoU=0,50, 101-nokta AP ve güven 0,25 P/R/F1 ile çalıştırıyor; test split'i kullanmıyor ve CUDA yoksa duruyor. İlk pilotta bütün dosya yollarını bir liste halinde verme davranışı batch sınırını aşıp RTX 2050'de OOM oluşturdu. Bir görüntüde model denemesiyle teşhis ettim; veri akışını en fazla 4 görüntülük sabit batch'lere böldüm. 500 görüntülük iki-model pilotu tamamlandı. Eski `half` uyarısını önlemek için kurulu Ultralytics API'sinde `quantize=16` kullandım.
- Tam 22.000 görüntü RTX 2050 üzerinde işlendi: YOLO26s mAP@50 **0,3327**, 71,26 görüntü/sn ve 308,74 sn; RT-DETR-L **0,4934**, 26,01 görüntü/sn ve 845,93 sn. (Bu yalnızca tahmin/preprocess hattı hızıdır; web tam video FPS'i değildir.) RT-DETR AP@50 her beş sınıfta daha yüksek; YOLO F1@0,25 otomobil/otobüs/yayada daha yüksek çıktı. Motosiklet F1 0,193 / 0,274 ve yaya F1 0,295 / 0,213 olarak düşük kaldı; mAP ölçütü kapandı ama bu skorlar iyileştirme ihtiyacını gösteriyor.
- Sonuçlar `data/evaluation/mio_tcd_subset/model_comparison.json` ve `RESULTS.md` içine yazıldı; uygulamada COCO panelinden ayrı trafik-kamera paneli eklendi. Tam `AppTest`'te panel göründü ve istisna yok. Anotasyon eşlemesi/split/AP sentetik kontrolleri, `--validate-only`, `py_compile` ve `git diff --check` geçti; paket kurulmadı.
- Trafik kamerası mAP@50 kabul maddesi **ölçüm yapılmış** olarak kapandı, fakat test görüntüleri aynı resmi train havuzunun görüntü-bazlı holdout'udur ve kaynakta kamera grubu yoktur; yeni kamera genellemesi iddia edilmiyor. Geniş IDF1/HOTA ve nesne-çifti olay P/R/F1 açık kaldı. Genel ilerleme yaklaşık **%92**.

### 2026-12-16 — IDF1/HOTA hesaplarını TrackEval referansına göre düzeltme

- Takip değerlendiricisini gözden geçirirken IDF1'in önce kare içi tekil eşleştirme yapıp sonra iz ataması kullandığını; HOTA'nın ise her IoU eşiğinde yalnız kutu IoU'su ile eşleştirme yaptığını buldum. Bunlar TrackEval referansındaki global ID sayımı ve HOTA küresel iz hizalamasıyla aynı değildi.
- Yerel `scripts/evaluate_tracking_sample.py` kodunu referanstaki formüle göre güncelledim: IDF1 tüm IoU-eşikli kare/iz çiftlerini global iz atamasından önce biriktiriyor; HOTA kare içi IoU-normalize iz eşleşmelerinden global hizalama kurup hizalama×IoU ağırlığıyla eşleştiriyor. Çok sınıflı “overall” artık sınıfları birbirine yanlış eşleştirmiyor; IDF1 sınıf sonuçları üzerinden mikro toplanıyor, HOTA sınıf ortalaması olarak raporlanıyor.
- Dört kayıtlı model/sahne tahmini yeniden ölçüldü. YOLO26s sonuçları değişmedi: video3 IDF1/HOTA 1,0000/0,7573, video4 0,8750/0,6032. RT-DETR-L video3 IDF1 0,3077→0,4615 ve HOTA 0,2815→0,3179; video4 HOTA 0,3684→0,3941, IDF1 0,4828 kaldı. Güven eşiği taraması da yeni IDF1 yöntemiyle yeniden üretildi; video3'te 0,20 eşiği 0,480 IDF1 verse de video4'te 0,4828 verdi. Varsayılanı değiştirecek genellenebilir eşik bulunmadı.
- JSON sonuçları, model karşılaştırma tablosu ve iki sahne README'si güncellendi. Kabul listesinde daha önce MIO-TCD ölçümünden önce yazılmış “mAP etiketlerini tamamla” engeli kaldırıldı; ölçüm kanıtı kapalı, kamera ayrımı ve düşük yaya/motosiklet performansı sınırlama olarak kaldı. Genel ilerleme yaklaşık **%92**; kapsamlı çok-izli IDF1/HOTA ve bağımsız risk P/R/F1 hâlâ açık.
- Teknik karşılaştırma resmî [TrackEval HOTA](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py) ve [Identity](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/identity.py) kaynaklarıyla yapıldı. UA-DETRAC resmî sayfası 100 trafik videosu/140 bin üzeri anotasyonlu kare vaat ediyor, ancak bağlı eski Albany arşivi artık ana üniversite sayfasına yönleniyor ve Google Drive resmî görsel arşivi indirme isteğine arşiv yerine HTML döndürüyor; bu yüzden ölçü doğrulanamayan bir veri indirmedim. Yeni paket kurulmadı.

### 2026-12-16 — Trafik mAP ölçümüne göre giriş çözünürlüğünü seçme

- Uygulamanın ilk kare ve tam video YOLO/RT-DETR çağrılarının 1280 px kullandığını doğruladım. Önce aynı 22.000 görüntülük MIO-TCD holdout’unda YOLO26s’i 1280 px, FP16, batch=1 ile RTX 2050 üzerinde çalıştırdım. 100 görüntülük ilk pilotta yaya/motosiklet yoktu; pilotu karar için kullanmadım ve tam holdout’u tamamladım.
- 1280 px sonucu mAP@50 **0,1343** oldu; mevcut 640 px sonucu **0,3327** idi. Beş sınıfın tümünde AP@50 düştü. Yaya F1 0,2955→0,1896, motosiklet F1 0,1934→0,0453; bu iki sınıfın recall’ı sırasıyla 0,284→0,136 ve 0,133→0,024 geriledi. 1280 px koşusu 945,64 sn / 23,27 görüntü-sn sürdü; 640 px eski ölçüm batch=4 olduğu için hızları doğrudan kıyaslamadım.
- Değerlendiriciye `--imgsz` (640/960/1280) ve `--model` (YOLO26s/RT-DETR-L/her ikisi) seçenekleri eklendi. İki uygulama inference yolu tek `DETECTOR_IMAGE_SIZE=640` ayarını kullanıyor. MIO-TCD sonuç paneline 640/1280 sınıf ölçümü eklendi; README, ham veri notu ve MIO sonuç raporu güncellendi.
- Uygulama ayarı MIO-TCD sabit holdout’unda ölçülen sonuçla seçildi; son kullanıcının farklı kamera çözünürlükleri için görsel doğrulama hâlâ gerekli. Yeni paket kurulmadı. Yaklaşık proje ilerlemesi **%93**; kapsamlı IDF1/HOTA ve nesne-çifti risk P/R/F1 hâlâ açık.

### 2026-12-16 — UA-DETRAC testinde çok izli takip ölçümü

- Önceki takip yer-gerçeği yalnız iki kullanıcı trafiği videosunda seçilmiş 8–9 motosiklet karesiydi. UA-DETRAC’ın resmî test XML anotasyonlarından `MVI_39501` seçildi: tüm 540 ardışık kare, 5.778 otomobil/van+otobüs kutusu, 23 otomobil/van ve 5 otobüs izi. `car+van→car`, `bus→bus`; `others` ile resmî göz ardı bölgeleri puan dışında tutuldu.
- Etiket ZIP’leri (train 12,2 MB, test 11,7 MB) resmî Drive klasöründen alındı. Görsel ZIP’i 9,2 GB olduğundan tamamı indirilmedi: resmî paylaşım HTTP byte-range destekliyor, bu yüzden yalnız `MVI_39501` kareleri alındı (540/540, 960×540). `scripts/prepare_ua_detrac_tracking.py` bu hazırlık ve değerlendirme hattını yeniden üretir; görüntüler `.gitignore` kapsamındadır, ham ZIP’ler de Git dışında bırakıldı.
- İlk GPU denemesi 540 görüntüyü Python listesi olarak verince Ultralytics tümünü tek batch saydı ve 4 GB RTX 2050 belleğinde OOM oldu. Kaynağı sıralı kare klasörüne çevirdim; ByteTrack kalıcı iz durumuyla kareleri tek tek işledi. Bu değişiklikten sonra tüm 540 kare RTX 2050/FP16/640 üzerinde tamamlandı: 6,644 sn çıkarım/takip, 81,281 kare/sn. Kod GPU yoksa CPU'ya düşmek yerine hata verir. Paket kurulmadı.
- TrackEval referans algoritmasını kullanan yerel değerlendiriciyle YOLO26s+ByteTrack IDF1=**0,6627**, sınıf ortalaması HOTA=**0,5244** verdi. Otomobil/van IDF1/HOTA 0,6146/0,4203; otobüs 0,7809/0,6285. Tahmin, metrik, tam anotasyon, manifest ve sınırlamalar `data/evaluation/ua_detrac_test/MVI_39501/` içine yazıldı. Streamlit takip karşılaştırma paneline sınıf bazlı sonuçlar eklendi.
- `prepare-only` ile 540 görsel ve anotasyon sayısı/çözünürlük eşleşti; tam GPU takip çıktısı üretildi; metrik komutu, `py_compile` ve `git diff --check` başarılı. Genel ilerleme tahmini **%94**: kapsamlı çok-izli iki sınıf ölçümü artık var; ikinci kamera, yaya/motosiklet için iz GT’si, bağımsız risk P/R/F1 ve ölçülü yol kalibrasyonu hâlâ açık.

### 2026-12-16 — İkinci kamera sekansında takip doğrulaması

- İlk UA-DETRAC sonucunun tek sahneye bağlı kalmaması için test bölümünden farklı bir kamera görünümü olan `MVI_40774` eklendi. İlk kareyi görsel kontrol ettim: `MVI_39501` gündüz yoğun arter; `MVI_40774` gece kavşağı. İkinci sekansın 950/950 karesi, 15 otomobil ve 1 otobüs izi, 5.627 otomobil/van ve 760 otobüs kutusu anotasyonlarla eşleşti.
- YOLO26s+ByteTrack RTX 2050/CUDA/FP16/640 px üzerinde ikinci sahneyi 9,381 sn ve 101,273 kare/sn ile işledi. IDF1/HOTA: otomobil/van 0,9224/0,8237, otobüs 0,9967/0,9162, overall 0,9327/0,8700. İlk sahneyle sıra indeksleri birleştirilip tüm GT ve tahmin iz ID’lerine sahne öneki eklendi; bu, farklı görüntülerde aynı sayısal ID’nin yanlış eşleşmesini engeller.
- İki sahnenin 1.490 karesi ve 44 GT izi birleşik değerlendirildi: IDF1 **0,8016**, sınıf ortalaması HOTA **0,6913**. Otomobil/van 0,7877/0,6545; otobüs 0,8536/0,7281. Toplam model takip süresi 16,025 sn, kare sayısına göre 92,98 kare/sn; video MP4 kodlama süresini kapsamaz.
- Birleştirme betiği `scripts/combine_tracking_sequences.py`; birleşik GT, tahmin, manifest ve sonuç `data/evaluation/ua_detrac_test/combined/` altında. Uygulama tablosu artık her iki sahnenin ve birleşik sınıf satırlarını gösteriyor. Kabul listesi **%95**'e güncellendi; yaya/motosiklet/kamyon iz GT’si, riskli olay nesne-çifti precision/recall/F1 ve yol kalibrasyonu açık kaldı.
- İki sahne ayrı ayrı GPU’da işlendi; birleşik TrackEval referanslı IDF1/HOTA hesaplandı. Kare/etiket adetleri ve çözünürlük doğrulandı; AppTest yeni tabloyu ve açıklamasını buldu, istisna yok. `py_compile` ve `git diff --check` temiz.

### 2026-12-16 — MOT17 yaya takibi ve isteğe bağlı yüksek çözünürlük modu

- Yaya IDF1/HOTA ölçümü için [MOTChallenge resmî MOT17 verisinden](https://motchallenge.net/data/MOT17/) MOT17-02-FRCNN (600 kare, 62 iz, 18.581 kutu) ve MOT17-04-FRCNN (1.050 kare, 83 iz, 47.557 kutu) değerlendirildi. Her iki sahnede YOLO26s+ByteTrack 640 ve 1280 girişte GPU üzerinde çalıştırıldı. 1280 px IDF1/HOTA'yı sırasıyla 0,3381/0,2922→0,3934/0,3278 ve 0,4075/0,3652→0,5556/0,4789 artırdı; yanlış izler 1.708→2.906 ve 3.952→9.480 yükseldi, hız yaklaşık yarıya düştü.
- Uygulamaya varsayılanı kapalı, yalnız YOLO26s'te görünen “Küçük/uzak yayalar için yüksek çözünürlüklü ek geçiş” seçeneği eklendi. İkinci 1280 px geçişinde ilk geçişteki kişi kutuları değiştirilir, araç sonuçları korunur. Her iki geçiş aynı GPU üzerinde ayrı ByteTrack başlangıcıyla çalışır; kare sayısı uyuşmazsa analiz durur. Seçenek analiz parmak izine ve JSON raporuna yazılır; eski etiketler yeni analiz kipine taşınmaz.
- Projedeki 938 karelik gerçek trafik videosunda iki geçişli tam analiz tamamlandı: 938 kare, GPU aygıtı 0 (RTX 2050), 108.389.001 bayt MP4, uçtan uca 16,35 kare/sn. Ayrı 30 karelik gerçek-video kontrolünde giriş, tahmin JSON'u ve MP4 kare sayıları 30/30/30 eşleşti; CUDA aygıtı 0 kullanıldı. AppTest'te yeni seçenek varsayılan kapalı ve istisnasız yüklendi.
- İndirilebilir JSON raporundaki eski takip ve trafik mAP açıklamaları güncel kanıtla yenilendi. Kabul listesi, README ve bu günlük yaya takip kapsamını ve sınırlamalarını belirtiyor. `py_compile` ve `git diff --check` başarılı; bu iş için yeni paket kurulmadı.
- Genel kabul ilerlemesi yaklaşık **%96**. Yaya takip ölçümü ve isteğe bağlı iyileştirme artık var, fakat yanlış iz artışına karşı seçeneği varsayılan yapmadım. Motosiklet/kamyon için kapsamlı IDF1/HOTA, bağımsız nesne-çifti risk P/R/F1 ve fiziksel yol kalibrasyonu hâlâ açık.


### 2026-12-24 — Tüm yakınlaşma bölümleri ve çift/zaman değerlendiricisi

- Risk hesabının yalnız çift başına en yüksek puanı ve ekranda ilk 20 çifti saklama sınırı giderildi. Tüm desteklenen yakınlaşma bölümleri başlangıç/bitiş, tepe puanı, kare sayısı ve iki takip ID'siyle takip JSON'una (şema 2) ve birleşik rapora eklenir. Ayrı indirme düğmesi var. Saatlik grafik artık bütün bölümleri başlangıç saatine göre sayar; doğrulanmış tehlikeli olay sayısı olarak sunulmaz.
- Kayıtlı gerçek `traffic_video4` tahminleri (938 kare) yeniden işlendi: 20 görüntülenen çifte karşı 360 yakınlaşma bölümü. Kaynak SHA256 ve bütün bölümler `data/evaluation/traffic_video4_risk_episodes.json` içinde. Fazla aday sayısı yanlış alarm probleminin çözülmüş olduğu anlamına gelmez.
- `risk_events.py` ve `scripts/evaluate_pair_risk.py` bağımsız referans kimlikleri ve eksiksiz incelenmiş zaman aralığı üzerinde bire bir çift/zaman eşleştirmesi yapar. Kaçırılan çiftler FN, yinelenen tahminler FP sayılır; tümüyle inceleme dışındaki tahminler ayrıca bildirilir. Protokol ve dosya biçimi `data/evaluation/PAIR_RISK_PROTOCOL.md` içinde.
- Anlamlı sınır kontrolleri: hiç alarm olmayan iki olayda FN=2; ters ID sırası aynı çifte eşleşti; yinelenen alarmlar ve başka çift FP oldu; maksimum eşleştirme için yeniden atama gereken örnek geçti; eksik inceleme ve model-ID referansı reddedildi. Sentetik doğrulamalar algoritmayı denetler; gerçek risk başarı metriği değildir.
- Streamlit arayüzünde gerçek trafikten geçici 60 karelik klip, yaya ek geçişi açıkken RTX 2050 üzerinde işlendi: 60 tahmin karesi, 10 bölüm, saatlik toplam=10, arayüz hatası yok; 10,34 uçtan uca kare/sn. Mevcut pilot tahmin dosyaları değiştirilmedi. Yaya seçeneğiyle aynı widget anahtarına analiz sonunda yazma hatası düzeltildi; işlenmiş kip ayrı anahtarda tutulur. Ek geçiş sonucu ayrı dosya adı kullanır, ilerleme çubuğu video oluşturulurken geriye düşmez.
- I see you birleşik CSV'leri denetlendi; toplam 270.270 yörünge satırında çift bazında tehlikeli/tehlikesiz etiket yok. Sınıf toplamlarını tek tek örneklere uydurmak yerine kaynak denetimi kaydedildi; bu dosyalardan F1 üretilemedi. Yeni paket kurulmadı. Genel ilerleme %96 korunuyor; gerçek bağımsız etiketleme hâlâ gerekli.


### 2026-12-24 — Web üzerinden bağımsız çift/zaman etiketi toplama

- Video bilgilerinin altına “Tüm videodan bağımsız risk olayı etiketle” bölümü eklendi. İnsan, kaynak videoyu izleyerek kendi referans nesne adlarını, olay başlangıç/bitişini ve incelenen zaman aralığını girer; modelin kaçırdığı olayları da ekleyebilir. Model adayları tabloya otomatik taşınmaz.
- Taslak kaydetme, kalıcı kayıt yükleme ve ölçüm CLI'sine uygun JSON indirme eklendi. Kayıtlar tam video SHA256 değeriyle ayrılır; model değişiminden etkilenmez. İki farklı nesne, sonlu/geçerli zamanlar, olayın inceleme aralığında olması ve yinelenen satırlar denetlenir. Tam inceleme beyanı, model önerilerinden bağımsız inceleme beyanını gerektirir. Bunlar etiketleyenin beyanıdır; bağımsız ikinci denetim yerine geçmez.
- Depolama ve doğrulama `pair_annotations.py` içinde. Geçici dizinde kayıt/yeniden yükleme, farklı video izolasyonu, boş normal aralık, geçersiz/eksik nesne adı, yinelenen olay ve aralık dışındaki olay kontrolleri geçti. Web formunda AppTest ile taslak→tam inceleme→yeniden yükleme akışı geçti; gerçek anotasyon klasörüne sentetik etiket yazılmadı. Kısıtlı oturumun beklenen GPU uyarısı korunurken form çalıştı.
- Formun ürettiği referans sözleşmesi CLI ile uçtan uca kontrol edildi: sentetik tek etiketli çift ve boş tahmin için FN=1/recall=0 hesaplandı. Bu yazılım doğrulamasıdır; gerçek trafik risk başarımı değildir. `py_compile` ve `git diff --check` başarılı; yeni paket kurulmadı.
- Genel ilerleme yaklaşık %96 korunuyor. Gerçek bağımsız etiketler ve model-ID→referans-ID eşlemesi henüz tamamlanmadığından risk P/R/F1 kabul maddesi açık. Kullanım adımları `data/evaluation/PAIR_RISK_PROTOCOL.md` içinde güncellendi.


### 2026-12-24 — Bağımsız risk etiketlerinden web üzerinde metrik ve rapor

- Tam analizin risk bölümüne referans-ID eşleme tablosu ve hesaplama düğmesi eklendi. Kullanıcı model kimliklerini kutulu videodan denetleyerek referans nesnelere bağlar; taslak veya bağımsız inceleme beyanı olmayan referansla metrik gösterilmez.
- Eşlenmeyen alarm nesneleri ölçümden düşürülmez. Aynı fiziksel nesneye eşlenen iki model kimliğinin oluşturduğu sahte çift FP adayı olarak korunur. Hiç tahmin üretilmeyen etiketli çiftler FN olur. Bir kimlik zaman içinde başka nesneye geçiyorsa tek adla eşlemenin uygun olmadığı arayüz ve protokolde belirtilir.
- Eşleme, karar/zaman IoU eşikleri, etiketleyen, video/kanıt özeti, incelenen aralık ve sonuç JSON indirilebilir. Bağımsız çift/zaman metriği birleşik rapora ayrı alan olarak eklenir; yalnız aday etiketlerinden hesaplanan metrikle karıştırılmaz. Referans veya analiz değiştiğinde önceki sonuç kullanılmaz.
- Doğrulama: bilinen/eşlenmeyen/yinelenen-nesne ve kaçırılan çiftler içeren sentetik örnekte TP=1, FP=2, FN=1. AppTest'te boş model tahminleri ve tek referans olayı FN=1 verdi; referans taslağa çevrilince sonuç gizlendi; uygulama açılışı istisnasız. Gerçek anotasyon klasörüne sentetik etiket yazılmadı. Derleme ve diff kontrolleri başarılı; paket kurulmadı.
- Bu, kullanıcı gereksinimindeki ölçüm/rapor akışını tamamlayan yazılım geliştirmesidir; bağımsız insan etiketleri henüz elde edilmediği için gerçek risk doğruluk kabulü açık ve genel tahmin %96. Bağımsız kontrolü yapabilecek kişi kullanıcıya soruldu; diğer açık maddeler üzerinde çalışma sürdürülebilir.


### 2026-12-24 — Kamyon takip ölçümü için resmî KITTI hazırlığı (sürüyor)

- Kamyon iz değerlendirmesi açığı için resmî KITTI tracking train etiket ZIP'i alındı (2.259.128 bayt). Seçilen 0001/0006 sekanslarının etiketleri: 447+270=717 kare, 2+2=4 kamyon izi ve 77+101=178 kamyon kutusu. Seçim ve ZIP SHA256 özeti `data/evaluation/kitti_tracking/selection_audit.json` içinde. İlk konuşma özetindeki toplamlar etiket satırlarıyla yeniden sayılarak düzeltildi.
- Görüntü ZIP'i 15.813.146.295 bayt; sunucu HTTP Range destekliyor. Yeni betik `scripts/evaluate_kitti_truck_tracking.py` yalnız seçili sekans üyelerini okur, ZIP CRC/görüntü boyutu ve kare sırasını denetler; görüntüler ve ham etiket ZIP'i Git dışında bırakılır. Araç üzerindeki hareketli kamera verisi olduğundan sabit trafik kamerası genellemesi veya resmî KITTI truck leaderboard sonucu olarak sunulmayacak.
- Tek bağlantı yavaş olduğu için başlattığım aktarım SIGINT ile kontrollü durduruldu ve terminal çıkışı doğrulandı. Mevcut kareler korunarak dört eşzamanlı aralıkla sürdürüldü. Son kontrolde ilk sekansın 64/447 görüntüsü hazır; veri hazırlığı canlı oturumda devam ediyor. Bu kayıt tamamlanmış ölçüm değildir. CPU'ya düşmeden GPU değerlendirmesi ve IDF1/HOTA hesapları veri hazırlığından sonra yapılacak.
- Yeni paket kurulmadı; betik derlemesi başarılı. Genel ilerleme %96; kamyon metrik maddesi henüz kapatılmadı.


### 2026-12-24 — Yaya takip ölçümlerini web karşılaştırmasına bağlama

- Kamyon aktarımı aynı canlı oturumdan izlenirken uygulamadaki “Yaya ve kamyon: ek takip ölçümleri” paneli tamamlandı. Mevcut iki MOT17 sekansı için 640/1280 px dört gerçek ölçüm satırı gösterilir: IDF1/HOTA, GT iz/kare sayısı, IDFP/IDFN ve model takip hızı. Kaynak kamera farkları ve ölçüm kapsamı panelde açıklandı.
- Panel, gelecekte KITTI metrik/manifest/çalıştırma özeti birlikte hazır olduğunda kamyon satırlarını okur; yarım indirilmiş sekansı başarı skoru gibi göstermez. Arayüzün her yeniden çalışmasında büyük tahmin JSON'ları okumaması için küçük çalıştırma özeti dosyaları üretildi; iki veri hazırlık betiği de yeni ölçümlerde bu dosyaları yazar.
- AppTest panelde dört MOT17 satırını, 640/1280 girişlerini ve kayıtlı IDF1 değerlerini birebir doğruladı; tamamlanmamış KITTI satırları görünmedi ve istisna yok. Derleme ve diff kontrolleri geçti; paket kurulmadı.
- Aktarım son ilerleme çıktısı 0001 sekansında 128/447 kare. Aynı canlı işlem izleniyor; ikinci sekans ve GPU ölçümü henüz tamamlanmadı. Genel ilerleme %96 korunuyor.


### 2026-12-24 — KITTI kamyon takip karşılaştırması tamamlandı

- Canlı aktarım aynı oturumdan tamamlandı: 0001 sekansının 447/447, 0006'nın 270/270 karesi; toplam 717 kare, 4 kamyon izi, 178 kamyon kutusu. Sekansların tamamı 1242×375; dosyalar açıldı, ZIP CRC ve kare sırası kontrol edildi. 15,8 GB arşivin tamamı alınmadı; yalnız seçilen sekanslar HTTP aralıklarıyla çıkarıldı. Süreyi uzatan sunucu aktarımıydı; aynı çalışan iş sırf gözlem süresi doldu diye yeniden başlatılmadı.
- YOLO26s ve RT-DETR-L, aynı 640 px/FP16/ByteTrack protokolünde RTX 2050 üzerinde iki sekansın tüm karelerini işledi. 0001 IDF1/HOTA: YOLO 0,0714/0,0697, RT-DETR 0,2662/0,2817. 0006: YOLO 0,3109/0,2446, RT-DETR 0,3608/0,2978. Model takip hızları sırasıyla 86,52/27,49 ve 70,46/25,45 kare/sn; MP4 kodlama hariç.
- RT-DETR iki sahnede de daha yüksek IDF1/HOTA verdi; her iki modelin yanlış kimlik eşleşmesi ve kaçırma sayıları yüksek. Bu örneklerden eşik veya varsayılan model seçilmedi. Sadece kamyon sınıfı ve toplam dört iz ölçüldü; veri hareketli araç kamerasından geldiğinden sabit trafik kamerası genellemesi değildir. Resmî KITTI leaderboard'unun Truck ölçütü olarak sunulmaz.
- İlk GPU çalıştırmasının tahmin şemasında görüntü boyutları eksikti; değerlendirici haklı olarak durdu. Boyut alanları eklendi, tam sekans yeniden çalıştırıldı ve bütün GT/tahmin kareleri, kutu adetleri, sıra indeksleri ve boyutları eşleşti. Her iki model tahmini, metrik, çalıştırma özeti, protokol ve makine karşılaştırması `data/evaluation/kitti_tracking/` altında.
- Web panelinde dört kamyon satırı dört mevcut MOT17 satırına eklendi. AppTest toplam sekiz satırı, iki model adını ve dört KITTI IDF1 değerini birebir doğruladı; istisna/sonuç-okuma uyarısı yok. Derleme ve diff kontrolleri geçti; yeni paket kurulmadı. README/kabul listesi güncellendi.
- Genel ilerleme %96 korunuyor. Kamyon için ilk tam-sekans bağımsız veri tanılaması artık var; geniş sabit-kamera kamyon/motosiklet takibi, bağımsız insan risk etiketleri ve fiziksel yol kalibrasyonu hâlâ açık. Düşük ölçüm skorunu kabul maddesi tamamlanmış gibi saymıyoruz.


### 2026-12-24 — Motosiklet takibini iki tam VisDrone sekansında ölçme

- Resmî VisDrone2019-MOT doğrulama arşivi aralık okumayla incelendi. Resmî MOT sıralaması beş sınıfla sınırlı olsa da yayımlanan etiketler motor=10 sınıfında kareler arası target_id içeriyor. İki sekans seçildi: uav0000137_00458_v (233 kare, 20 motor kimliği, 2.970 kutu), uav0000305_00000_v (184 kare, 13 kimlik, 1.066 kutu). Toplam 417 kare/33 kimlik/4.036 kutu; motor ID'lerinde sınıf değişimi yok.
- İki örnek kare görsel olarak incelendi: yoğun eğik kavşak ve küçük nesneli tepeden kavşak. 1.602.397.759 bayt arşivin tamamı indirilmedi; yalnız yaklaşık 146 MB sıkıştırılmış sekans üyeleri dört eşzamanlı aralıkla alındı. CRC, sıralı kare numaraları, görüntü açılması ve sekans boyutları (2688×1512 / 1904×1071) doğrulandı. Ham etiketler ve görüntüler Git dışında.
- YOLO26s ve RT-DETR-L, aynı 640 px/FP16/ByteTrack protokolünde RTX 2050'de çalıştı. İlk sekans IDF1/HOTA: YOLO 0,2001/0,1527; RT-DETR 0,2110/0,1942. İkinci: YOLO 0,0000/0,0000 (hiç takipli motor tahmini yok), RT-DETR 0,1619/0,1907. Bunlar başarı yüksekmiş gibi sunulmadı.
- Küçük motorlar için YOLO 1280 px karşılaştırması iki sekansın tamamında yapıldı. İlk sahnede IDF1/HOTA 0,1860/0,1518; ikinci sahnede sıfır kaldı. Çözünürlük artışı iyileştirmediği için varsayılan veya motosiklet filtresi değiştirilmedi. Sorun, temel dedektörlerin bu kamera görünümüne genellemesinde; ölçülmemiş yeni bir filtre eklenmedi.
- Betik `scripts/evaluate_visdrone_motor_tracking.py`. Tüm GT/tahmin/metrik/çalıştırma özeti, makine karşılaştırması ve kapsam/protokol `data/evaluation/visdrone_tracking/` içinde. score=1 motorlar puanlanır; score=0/ignored/others bölgeleri kurallı olarak dışlanır. Uygulamanın rider/belirsizlik filtreleri dahil edilmedi; resmî MOT leaderboard sonucu olduğu iddia edilmez.
- Uygulama paneli “Yaya, motosiklet ve kamyon: ek takip ölçümleri” olarak güncellendi. Altı VisDrone satırı (iki model 640 ve YOLO 1280) eklendi; toplam 14 karşılaştırma satırı. AppTest motosiklet satırlarını, sınıf/çözünürlükleri ve bütün IDF1 değerlerini doğruladı; istisna yok. Derleme ve diff kontrolleri geçti. Yeni paket kurulmadı.
- İlerleme tahmini %96 korunuyor. Motosiklet ölçümünün kapsamı büyüdü fakat düşük gerçek başarım, insan tarafından bağımsız risk etiketleri ve fiziksel yol kalibrasyonu açık. Sıradaki anlamlı iyileştirme, eşiği bu doğrulama sahnelerine uydurmak yerine eğitim/holdout ayrımını koruyarak dedektörü trafik görüntülerine uyarlamak.


### 2026-12-24 — Trafik dedektörü uyarlama verisi ve GPU eğitimi başlatma

- Motosiklet/kamyon tanılamalarının düşük kalmasından sonra, kurulu PyTorch/Ultralytics ve yerel YOLO26s/YOLO26n ağırlıkları kontrol edildi. RTX 2050/CUDA erişilebilir, yaklaşık 3,6 GB boş GPU belleği ve 163 GB disk alanı var; yeni paket kurulmadı. Gerekli font da zaten mevcut.
- Mevcut MIO test ayrımı değişmeden korundu: 22.000 görüntü, 21.579 farklı SHA256 içerik. Kalan 88.000 görüntüde belirsiz/göz ardı kaynak nesnesi içermeyen 69.278 görüntülük havuzdan sınıf dengeli seçim yapıldı. Testle veya seçilmiş adaylarla aynı içeriğe sahip 503 aday elendi. 4.000 eğitim/1.000 iç doğrulama görüntüsü, toplam 5.000 farklı içerik; testle isim veya içerik çakışması yok. Kamera grubu bulunmadığı için yakın sahne/kamera sızıntısı dışlanamıyor.
- Eğitim kutuları: otomobil 9.927, kamyon 2.576, otobüs 1.198, yaya 1.646, motosiklet 731. İç doğrulama: 2.399/681/319/396/166. 5.000 YOLO etiket dosyasının sınıf kimlikleri ve normalizasyonu denetlendi; COCO'nun 80 sınıflı başlığı/kimlikleri korunur. CSV SHA256, tüm ayrımlar ve içerik özetleri `data/evaluation/mio_tcd_finetune/preparation_manifest.json` içinde.
- 32 eğitim/32 doğrulama görüntülük bir epoch GPU denemesi hatasız tamamlandı; bu puan kalite kanıtı olarak kullanılmadı. Ardından YOLO26s için 8 epoch, 640 px, batch=2, AMP, AdamW aday eğitimi başlatıldı. Son canlı kontrolde ilk epoch %58, GPU bellek kullanımı yaklaşık 0,86 GB. Eğitim sürüyor; tamamlandı veya model iyileşti denmedi.
- `scripts/prepare_mio_tcd_finetune.py`, `scripts/train_traffic_detector.py` ve `scripts/evaluate_adapted_traffic_detector.py` eklendi. Son betik eğitim bitiş kaydı ve yalnız iç doğrulamadan seçilmiş best.pt olmadan testi çalıştırmaz; temel YOLO/RT-DETR sonuçlarının dosyasını değiştirmeden ayrı karşılaştırma yazar. Aynı çalışma otomatik yeniden başlatılmaz. Derleme ve diff kontrolleri geçti.
- Uygulama ağırlığı henüz değiştirilmedi. Tam eski test karşılaştırması, bağımsız takip ve gerçek video kontrolü tamamlanmadan aday üretim modeli olmayacak. Genel ilerleme %96 korunuyor; bu kayıt veri hazırlığı ve eğitim başlangıcını belgelemektedir.


### 2026-12-24 — Uyarlanmış modelin eğitimi ve bağımsız karşılaştırması tamamlandı

- Aynı canlı GPU oturumu izlenerek 8/8 epoch tamamlandı. 4.000 eğitim ve 1.000 iç doğrulama görüntüsü kullanıldı; en iyi ağırlık yalnız iç doğrulamayla seçildi. İç doğrulama mAP@50=0,8749 ayrı kayıttır, test metriği yerine kullanılmadı. Tam eğitim bitiş kaydı oluşmadan ara checkpoint değerlendirmesine izin verilmedi.
- Eski sabit 22.000 görüntülük MIO testinde aday mAP@50 **0,7773**, önceki YOLO26s **0,3327**, RT-DETR-L **0,4934**. Beş sınıfın AP'si arttı: otomobil 0,5525→0,9023; otobüs 0,5106→0,9277; yaya 0,1850→0,5436; motosiklet 0,1257→0,7486; kamyon 0,2899→0,7645. Aday 260,08 sn / 84,59 görüntü-sn işledi. Kamera grubu bilgisi olmadığı için bu sonuç geniş kamera genellemesi değildir.
- Farklı kaynakların altı tam sekansında toplam **2.784 kare** GPU'da yeniden ölçüldü. Temel→aday IDF1: MOT17-02 0,3381→0,1364; MOT17-04 0,4075→0,3866; KITTI-0001 0,0714→0; KITTI-0006 0,3109→0,1351; VisDrone-0137 0,2001→0,1367; VisDrone-0305 0→0. HOTA da beşinde geriledi, birinde sıfır kaldı. MIO kazanımının başka kamera verisine taşınmadığı doğrulandı. Bu nedenle aday genel model olarak kabul edilmedi; varsayılan YOLO26s korundu.
- Yerel ağırlık çözümleyicisi, tamamlanmış gerçek eğitim kaydı olmayan adayı reddeder. KITTI/VisDrone/MOT17 betiklerine ayrı `yolo26s-adapted` çıktısı eklendi; temel model ölçümleri korunur. VisDrone'da yeni aday adının yanlış RT-DETR sınıfını seçmesi ilk çağrıda hata üretti; seçim koşulu düzeltilerek dört karşılaştırma tam olarak yeniden yapıldı. Yeni paket kurulmadı.
- Makine sonuçları `mio_tcd_finetune/adapted_model_comparison.json` ve `adapted_tracking_comparison.json`; ağırlık SHA256'sı kayıtlı. Web arayüzünde MIO üç-model tablosu ve altı aday takip satırı gösterilir; farklı kamera gerilemesi açıkça belirtilir ve kabul edilmemiş aday analiz seçeneklerine eklenmez. AppTest toplam 20 takip satırı/3 MIO modelini, puanları, uyarıyı ve temel modelin seçili kalmasını doğruladı. Derleme/diff kontrolleri başarılı.
- İlerleme %96 korunuyor. Bu deney trafik alanına uyarlamanın MIO tespitini artırabildiğini fakat tek-kaynak eğitiminin genel takip yeteneğini bozabildiğini gösterdi. Sonraki aday için önceden öğrenilen genel/kamera çeşitliliğini koruyan eğitim karışımı gerekir. Bağımsız insan risk etiketleri ve fiziksel yol kalibrasyonu hâlâ açık; %100 ilan edilmedi.


### 2026-12-25 — Kalibre risk birim hatası ve rapor akışının doğrulanması

- Metre koordinatındaki risk hesabına 1 piksel/sn için tasarlanmış eşiğin uygulanması, göreli hızı 1 m/sn altında kalan tüm yaklaşımları eliyordu. Kalibre yol düzleminde sıfıra yakın hareket kontrolü ayrı yapıldı (hız karesi 1e-8); kalibrasyonsuz eski eşik korundu. Doğrusal ve sabit-dönüş kiplerinde 0,5 m/sn yaklaşma iki farklı görüntü ölçeğinde artık bulundu; duran/paralel/uzaklaşan/yanal ayrık örnekler alarm üretmedi.
- 938 karelik kayıtlı gerçek-video tahminleri eski/yeni kalibrasyonsuz işlevle birebir aynı 307 çift verdi. `calibrated_risk_unit_checks.json` yazılım kanıtıdır; gerçek risk P/R/F1 olarak sunulmadı.
- `describe_risk_coordinates` ile analizde kullanılan birimler, konum tanımı, bölgeler ve dönüşüm matrisleri takip JSON'una/indirilebilir birleşik rapora eklendi. Eski analizlerde kaydedilmemiş konfigürasyon bilinmiyor olarak belirtilir; güncel ekrandaki ayarlar eski sonucun ayarı gibi sunulmaz.
- Kullanıcı gerçek yol mesafesini bilmediğini söyledi. Metre ölçeği tahminî kalır, saha doğrulaması yapılmış gibi işaretlenmez. Arayüz bu sınırlamayı açıkça gösterir.
- Gerçek trafikten 30 kare RTX 2050 üzerinde kalibre modda işlendi: giriş/tahmin/MP4 30/30/30, yaklaşık 15,60 uçtan uca kare/sn. Kalibrasyon konfigürasyonu JSON'a kayıpsız geçti, `field_measurement_verified=false` kaldı. Testteki 10×100 m boyutlar keyfî yazılım girdisidir; saha bilgisi değildir. Kanıt: `data/evaluation/calibrated_report_pipeline_check.json`; betik `scripts/verify_calibrated_report_pipeline.py`.
- Bu kontrol, doğrudan scripts/ komutlarının `risk_events` gibi proje kökü modüllerini bulamadığı import hatasını ortaya çıkardı; ortak `load_app_helpers` proje kökünü import yoluna ekleyecek şekilde düzeltildi. Kontrol yeniden çalıştırılarak başarıyla tamamlandı. Derleme/diff kontrolleri başarılı; yeni paket kurulmadı. Bağımsız insan risk etiketleri ve fiziksel ölçüm eksik olduğundan %100 kabul hâlâ açık.


### 2026-12-25 — Saatlik risk grafiğinde üç olay türünün tamamlanması

- Kabul listesinin saatlik risk görselleştirmesi incelendi: grafik yalnız yakınlaşmaları sayıyor, yakınlaşma listesi boşsa diğer risk türleri de görünmüyordu. Ani durma ve ters yön adayları saatlik özete ayrı sütun/renklerle eklendi; grafik yakınlaşma tablosundan bağımsız gösterilir. Aday toplamı üç türün toplamıdır, tekil araç veya doğrulanmış tehlike sayısı değildir. Eski yakınlaşma satırları ve puan alanı desteklenir.
- Kayıt tarihi/saati artık 10 saniye dahil her yoğunluk aralığında girilebilir. Saatlik risk gerçek saate hizalanır; kısa yoğunluk aralıkları video süresinde kalır. Analizde kullanılan tarih/saati oturumdan birleşik rapora taşıyan risk_zaman_tabanı alanı eklendi; sonradan değişen ekran ayarı eski sonucu değiştirmez.
- scripts/verify_hourly_risk_summary.py: saat sınırı/gece yarısı, üç türün adetleri, video-başlangıcı saatleri, eski satırlar, geçersiz zamanlar, 10 saniye yoğunlukta tarih/saati açma, yakınlaşmasız grafiğin AppTest ile çizilmesi ve JSON rapor aktarımı geçti. İlk kontrol, kurulu Streamlit sürümünün grafik türü adını yanlış aradığı için başarısızdı; doğru vega_lite_chart türüyle doğrulandı. Kanıt data/evaluation/hourly_risk_summary_check.json. Bunlar sentetik yazılım kontrolleridir; gerçek risk P/R/F1 değildir.
- Derleme ve diff kontrolleri geçti. GPU/tahmin hattı değişmedi, yeni paket veya veri indirilmedi. Bağımsız risk etiketleri, kullanıcı kamerasındaki takip başarımı ve ölçülü yol kalibrasyonu açık; genel tahmin %96, %100 kabul kanıtlanmadı.


### 2026-12-25 — Filtrelerin gerçek takip ölçümü ve yaya sürekliliği düzeltmesi

- Eski bağımsız takip JSON'larında güven puanları olmadığı için filtre etkisi bunlardan uydurulmadı. İki MOT17 sahnesi 1.650 kare ve iki kullanıcı videosu 1.189 kare olmak üzere toplam 2.839 kare mevcut YOLO26s/RTX 2050 ile beş sınıfta yeniden işlendi; güven puanları kaydedildi. Çıkarım ve metrik aşamaları ayrıdır; metrik yeniden hesabı GPU çıkarımını tekrarlamaz. Yeni paket/veri indirilmedi.
- prepare_display_detections sonrasındaki altı zamansal işlem postprocess_video_detections ortak işlevine alındı; uygulama ve değerlendirme aynı işlevi kullanır. İlk ölçümde filtreler MOT17 yaya IDF1/HOTA değerlerini belirgin düşürdü: 02 ham 0,3343/0,2914 → eski uygulama 0,2545/0,2498; 04 ham 0,4140/0,3693 → 0,3440/0,3144. Bunlar eski yalnız-yaya skorlarının tekrarı değildir; tüm beş sınıf takip edilmiştir.
- Küçük yaya güven kanıtı yalnız küçük kutu gözlemlerinden değil bütün aynı yaya izinden hesaplanır; mevcut eşikler değiştirilmedi. Sonuç: 02 IDF1/HOTA 0,2611/0,2528, 86 ek doğru kare eşleşmesi ve 1 ek IDFP; 04 0,3439/0,3144, doğru eşleşme aynı/20 ek IDFP. Kazanım sınırlı ve ikinci sahnede IDF1 az geriledi; genel iyileşme/kabul tamamlandı denmedi.
- Kısa moto izini yalnız kanıt süresi kadar uzatma denemesi kullanıcı scooter örneğinde doğru eşleşme kaybettirdiği için geri alındı; trial_limited_motor çıktıları saklandı. Son yaya düzeltmesinde aynı yakalamalar üzerinden iki kullanıcı motosiklet pilotunun bütün IDF1/HOTA/IDFP/IDFN değerleri eski işlevlerle birebir kaldı (9 ve 8 seçilmiş kare). Önceki farklı çalıştırmaların skorları bu kıyasın yerine kullanılmadı.
- Eski iki işlev baseline_filters.json içinde saklandı; geri oluşturulan tam kaynağın SHA256'sı ilk yakalamadaki app.py ile birebir doğrulandı. İlk kullanıcı-video çağrısındaki dizin yolu hatası çıkarımdan önce durdu; yol düzeltilerek çalıştırıldı.
- Betik scripts/evaluate_app_filter_tracking.py. Yöntem, sınırlamalar ve sayılar data/evaluation/app_filter_audit/README.md ve comparison.json içinde. Mevcut takip ölçüm paneline dört önce/sonra satırı eklendi; AppTest değerleri ve istisnasız başlangıcı doğruladı. Derleme/diff kontrolü geçti. Genel tahmin %96; motosiklet/yaya kaçırmaları, bağımsız risk etiketleri ve saha mesafesi doğrulaması hâlâ açık.


### 2026-12-25 — Gerçek tarayıcıdan GPU analizi ve rapor indirme

- Çalışan Streamlit sunucusu bulunmadı; mevcut .venv/paketler kontrol edilip 127.0.0.1:8501 üzerinde GPU erişimli başlatıldı. Gerçek tarayıcıda kısa trafik örneği seçilerek normal analiz düğmesi çalıştırıldı: 251 kare, RTX 2050, 6,45 sn / 38,90 kare-sn. Bu sonucun doğruluk metriği olduğu iddia edilmez.
- Birleşik JSON normal indirme düğmesinden alındı. Dosya SHA256 kaynak videoyla eşleşti; rapor ile ekranın kare/donanım/FPS ve saatlik 36 yakınlaşma + 1 ani durma + 2 ters yön = 39 aday bilgileri tutarlı. Dosyalar data/evaluation/browser_acceptance/ altında.
- Dosya seçici otomasyonu zaman aşımına uğrayıp bağlantısını kaybetti; uygulamaya yükleme başarılı denmedi. Tarayıcı yeniden bağlanıp mevcut örnek video akışı tamamlandı. Bu, doğrudan upload kabulünü kapatmaz. Sunucu açık, son analiz sekmesi kullanıcıya bırakıldı. Genel ilerleme tahmini %96; bağımsız risk etiketleri ve saha mesafesi gibi kalan kabul koşulları açık.


### 2026-12-25 — Gerçek videoda aynı motosiklete iki kimlik ve sahte risk çifti

- Gerçek tarayıcı raporunda en yüksek riskli çift moto #48 + moto #21 idi. Video Understanding ile kaynak videonun 7,9/8,07/8,23 saniye görüntüleri incelendi: bir motosiklet ve iki kişi var. Uzun motor izinin boşluğu tahminle doldurulurken yolcuya ait 11 karelik kısa ikinci iz tutulmuş; 10 ortak karede uzun iz tahminîydi. Eski iç içe-kutu filtresi bu geçişteki kutu kaymasını yakalamıyordu. Bu gözlem bağımsız ikinci insan anotasyonu sayılmaz.
- merge_motorcycle_gap_fragments yalnız en fazla 12 karelik kısa, en az 3 gerçek gözlemi olan bir izi; en az üç kat uzun izdeki çoğunlukla tahminî boşlukla ve gerçek ortak-kutu örtüşmesiyle birleştirir. Birden çok olası ana izde karar vermez. Doğrudan gözlenen ayrı motosikletler korunur; diğer sınıflar silinmez. Sırada kısa ID kopmalarını birleştirdikten sonra çalışması gerektiği ilk replay kontrolünde görüldü ve sıra düzeltildi.
- İlk görüntü kontrolünde yolcu kutusu motosikleti daraltıyordu. Gerçek ortak gözlemdeki taşıt boyutu ve yolcunun taşıt içindeki konumu kullanılarak boşluk geometrisi düzeltildi. Son 8,23 sn çıktısında motosiklet ve iki kişi tek moto #21 kutusunda görüldü. Önceki 7,9 sn gibi boşluk tahmini konum hataları tamamen bitmiş değildir; tam video kusursuz denmedi.
- Aynı tahminlerde dokuz yaklaşık etiketli kare: IDF1 0,8421→1,0000; HOTA 0,6173→0,7465; IDFP 2→0, IDFN 1→0. İki sahnedeki toplam 17 motosiklet etiketi sınırlıdır; ikinci sahne değişmedi (0,6667/0,4430). Tüm dört yakalamanın 2.839 karesinde motosiklet dışı nesneler birebir aynı; MOT17 metrikleri gereksiz tekrar çalıştırılmadı. İki fiziksel motosikletin doğrudan gözlenmesi, örtüşme kanıtı yokluğu, iki olası ana iz ve motosiklet boyutunu koruma yazılım kontrolleri geçti. Yinelenen iki ID arasındaki sahte risk adayı kalktı; gerçek risk P/R/F1 iddiası yok.
- Son kod RTX 2050'de gerçek 251 kareyi tekrar kodladı: giriş/takip/MP4 251, tek motosiklet ID=21, yaklaşık 46,43 uçtan uca kare/sn. Son MP4 Video Understanding ile tekrar görsel incelendi. data/evaluation/motorcycle_gap_output/corrected_traffic_video3.mp4, tracking_predictions.json, gpu_check.json. Tekrar: scripts/verify_motorcycle_gap_merge.py --render. Kanıt motorcycle_gap_merge_check.json.
- Takip JSON'una interpolated/rider_merged/gap_fragment_merged alanları ve processing_version eklendi. Analiz imzası değiştirildi; açık oturumdaki eski sonuç yeni kodun sonucu gibi tutulmaz. Önce/sonra panelinin güncel motosiklet satırı 1,0000/0,7465 gösterir; AppTest, derleme ve diff kontrolleri geçti. Üretilen MP4 Git dışında. Yeni paket/veri kurulmadı; risk/saha/kamera genellemesi kabul engelleri açık, ilerleme tahmini %96.


### 2026-12-25 — Ani durma/ters yön için de bağımsız ölçüm sözleşmesi

- Kabul denetiminde özgün üç risk türünün raporlandığı fakat bağımsız ölçümün yalnız yakınlaşma çiftlerini desteklediği görüldü. Etiketleme tablosuna tür ve inceleme kapsamı eklendi; yaklaşmada iki, ani durma/ters yönde tek referans nesne kabul edilir. Aynı nesne/zaman farklı türdeyse eşleşmez. Genel mikro ve tür başına TP/FP/FN/P/R/F1 üretilir. Yakınlaşma eşiği yalnız o türe uygulanır; diğer kural kararlarına yapay puan atanmaz.
- Stop tahmininin öncesi/sonrası hız kanıt penceresi ve ters yönün gözlenen iz aralığı yapılandırılmış adaylara taşınır. Bunlar tehlikenin fiziksel süresi değildir. Takip event_candidates ve birleşik rapor tum_risk_olay_adaylari tüm türleri içerir; eski risk_events yakınlaşma alanı korunur. Eski türsüz referanslar yalnız yaklaşmayı kapsar; yeni türleri sessizce negatif saymaz. Eski analiz dosyası yeni türleri kaydetmemişse UI yeniden analiz ister. Yeni işleme sürümü eski oturum sonucunu temizler.
- Bağımsız inceleme beyanı, tam aralık, doğru nesne sayısı ve yinelenmeyen referans zorunludur. Yinelenen model alarmları FP, hiç tahmin edilmeyen gerçek olaylar FN sayılır; kapsam dışı türler ayrıca raporlanır. Eski çift/zaman rapor alanı yalnız yaklaşma kapsamındayken doludur; yeni bagimsiz_olay_turu_risk_precision_recall_f1 tüm seçili türleri taşır.
- verify_typed_risk_evaluation.py: yanlış türü eşleştirmeme, FN/FP, yinelenen alarmlar/kimlikler, yalnız-yaklaşma eşiği, eski kapsam, geçersiz/taslak/bağımsız olmayan/tekrar referansları reddetme, UI’de eski/yeni referans ve dört satırlı ölçüm tablosu, CLI ve birleşik JSON aktarımı kontrol edildi. İlk UI denemesindeki __file__ test ortamı yolu düzeltildi; üretim hatası değildi. Sentetik 2TP/3FP/2FN yazılım örneğidir, gerçek trafik doğruluğu değildir.
- RTX2050 gerçek 251 kare yeniden analiz edildi; 34 yakınlaşma + 1 ani durma + 2 ters yön =37 yapılandırılmış aday kayıpsız aktarıldı. Tek moto ID korunuyor, yaklaşık 46,71 FPS; tüm zamanlar video sınırlarında. motorcycle_gap_output/gpu_check.json ve typed_risk_evaluation_check.json. Derleme/diff kontrolleri başarılı. Yeni paket/veri/eğitim yok. Bağımsız gerçek risk etiketleri, saha ölçüsü ve geniş kullanıcı-kamera doğruluğu açık; genel tahmin %96.


### 2026-12-25 — Gerçek video yükleme, kaldırma hatası ve son kabul denetimi

- Kurulu Streamlit 1.67 FileUploader test API'si bulundu; yeni paket kurulmadan gerçek UploadedFile üzerinden video yüklendi ve normal GPU analiz düğmesi çalıştırıldı. Dosya kaldırılınca eski processed_video tutuluyor, video_signature tanımlanmadan sonuç ekranında kullanıldığı için NameError oluşuyordu; hata fiilen yeniden üretildi.
- clear_analysis_results ortak işleviyle türetilmiş sonuçlar, süre/FPS/model alanları ve eski bağımsız ölçüm önbelleği temizlenir. Kaynak değişiminde de aynı işlev kullanılır. Kaynak yokken video/analiz kimliği ve oturum etiketleri temizlenir; diskteki insan etiketleri silinmez. Okunamayan videoda tespit/takip düğmeleri kapalıdır.
- verify_upload_workflow.py: gerçek dosya→RTX2050→251 kare, 45,32 FPS, 37 tür-bazlı aday, indirme kontrolleri; başka video seçme; eski gerçek sonucu tekrar çıkarım yapmadan yükleyip dosyayı kaldırma; bozuk MP4'te hata/kapalı analiz testleri geçti. İlk test beklentileri Streamlit'in eklediği .mpeg4 eşanlamlısını hesaba katacak biçimde düzeltildi; bu test biçim sorunu GPU çıkarımından önce duruyordu. Son başarılı kanıt upload_acceptance/check.json. Yerel OS dosya seçicisi sınandı denmedi.
- Özgün altı çalışma, web çıktısı ve ölçüm kanıtları mevcut dosyalarla denetlendi: acceptance_audit.json. İnsan risk referans dosyası hâlâ 0; kamera anotasyon incelemesi false/false; fiziksel ölçüm doğrulaması false. Son üç hedef turunda aynı dış-veri eksikliği sürdü, yeni gerçek etiket/ölçü gelmedi. Tamamlanan yazılım işleri bu dış kanıtların yerine geçmez. %100 kabul verilemez.
- Derleme ve diff kontrolü geçti. Yeni eğitim/indirme başlatılmadı. Kalan tam kabul için bağımsız insan/yer-gerçeği ve saha ölçümü gerekiyor; bu kanıtlar olmadan otomatik tekrarlar nihai amacı tamamlayamaz.


### 2026-12-25 — Yeniden etkinleştirilen hedef: bağımsız referans dosyası içe aktarma

- Hedef kullanıcı tarafından yeniden etkinleştirildi. Başlangıç kontrolünde hâlâ pair_reference dosyası yoktu. Bağımsız inceleyicinin bulunup bulunmadığı kısa soruyla iletildi; yanıt beklenirken gerçek veri gerektirmeyen dosyadan alma akışı tamamlandı. Yeni eğitim/veri indirme/paket kurulumu yapılmadı.
- Web etiketleme bölümüne JSON içe aktarma, etiketleyen/kapsam/olay sayısı önizlemesi ve açık kayıt düğmesi eklendi. Video SHA256, schema 1/2, reference kimlik uzayı, tür/kimlik sayısı, yinelenen olaylar, sonlu zamanlar, video süresi ve strict boolean beyanlar doğrulanır. Eski türsüz kayıtlar yalnız approach kapsamıyla normalleştirilir; taslak tam incelemeye dönüşmez. İçerik doğrulama insan incelemesinin doğruluğunu ispatlamaz.
- Kayıt okuma/yazma aynı doğrulamayı kullanır. Geçersiz içe aktarma eski kaydı değiştirmez; eski bozuk dosyada da yeni sağlam dosya alınabilir. Değiştirilmiş kaydın önceki baytları içerik özetli history dosyasında korunur; aynı kayıtta gereksiz yedek oluşmaz. Benzersiz geçici dosya ve atomik replace kullanılır, kalıntı temizlenir.
- İçeri alınan taslaktan önceki formun tamamlandı kutuları devralınmaz. Etiketleme/içe almanın GPU gerektirmediği belirtildi; analiz GPU zorunluluğu korunur.
- verify_reference_import.py: 11 bozuk/uyumsuz şema, başka video, video süre sınırı, taslak, eski kapsam, kaydı bozmama, eski/bozuk sürümün baytlarını yedekleme, gerçek FileUploader UI yükleme/kayıt/değiştirme/hata akışı geçici klasörde geçti. Gerçek proje etiket klasöründe yalnız önceki belirsiz aday dosyası kaldı; yapay örnekler insan etiketi olarak kaydedilmedi. Kanıt reference_import_check.json. Eski üç-tür UI/CLI/rapor kontrolü de yeniden çalıştırıldı.
- Kalan kabul engelleri aynı: bağımsız gerçek risk etiketleri, tam kullanıcı-kamera anotasyonları ve ölçülmüş yol geometrisi. Yeni içe aktarma bunların yerine geçmez. Genel tahmin %96; %100 kabul verilmedi.


### 2026-12-25 — Yeniden etkinleştirme sonrası dış veri engeli sürüyor

Referans içe aktarma tamamlandıktan sonraki kontrollerde gerçek pair_reference dosyası ve dış referans export dosyası hâlâ 0. Kullanıcı-kamera etiketleri human_reviewed/labels_complete=false; saha ölçümü field_measurement_verified=false. Bağımsız inceleyici sorusuna yeni yanıt/veri gelmedi. Bu kanıtlar olmadan nihai kabul tamamlanamaz; yeni veri gerektiği için hedef yeniden bloke durumuna alınır. Yazılım testi, model tahmini veya yaklaşık ölçü insan/saha kanıtının yerine geçirilmez.


### 2026-12-25 — Kullanıcı isteğiyle bağımsız etiket ve gerçek yol ölçülerinin bulunması

- Yalnız kullanıcıdan veri beklemek yerine resmî kaynaklar araştırıldı. Brno'nun eski sunucusu erişilemedi, yeni indirme iletişim istiyordu; e-posta gönderilmedi. Modelin tahmini homografi arşivleri saha ölçümü gibi kullanılmadı. CADP ve UTFPR resmî erişilebilir kaynakları seçildi. Yeni paket kurulmadı.
- CADP 1407 etiketindeki Colliding özniteliği bulundu; public Drive'daki aynı 001407 klasörü ve 221 görüntüye ulaşıldı, JPEG boyutları ve kare bazında SHA256 doğrulandı. VATIC sütunları/lost/occluded/generated doğru ayrıştırıldı. 20 görünür iz, 3.549 kutu; FarRegion maskelendi. RTX2050'de 221 kare: ham IDF1/HOTA 0,6872/0,6371; uygulama 0,7232/0,6468. Yaya IDF1 0,6641; bu üç sınıflı tek kamera denemesidir.
- İnsan etiketli gerçek fiziksel çarpışma ID0/2 ve 96–130 kareleri. Otobüs/otomobil görüntü eşleşmesi ve işlenmiş video Video Understanding ile incelendi. Özgün FPS doğrulanamadı; 25 FPS inceleme MP4'ü özgün hız diye sunulmadı. 20/25/30 FPS duyarlılığında gerçek uygulama çifti ID1/57'nin puanı 38/41/42, 60'a ulaşmıyor. Tüm yakınlaşma/ani durma/ters yön referansı olmadığı için gerçek risk P/R/F1 diye yazılmadı veya mevcut referans JSON'una sahte kapsam beyanıyla aktarılmadı.
- UTFPR birincil makalesinde gerçek 2,0×4,8 m ölçüm alanları ve 30,15 FPS bulundu. Resmî XML indüktif döngü hızları ve görüntü/şerit çizimi indirildi. Ham H264 ilk32MB (547659776 baytlık orijinalin bounded Range başlangıcı); yalnız ilk360 tam kareden sessiz11,94sn klip üretildi. Ham demux FPS varsayımı25 kullanılmadı. Şerit noktaları yazarın çiziminden sayısallaştırıldı; farklı ROI içeren lanes.xml ölçü alanı diye yorumlanmadı.
- Üç şeritte bağımsız homografiler, model kutusu alt-orta noktası ve sabit GT gözlem penceresi ile hız ölçüldü. 9 uygun sensör referansının8'i tekil eşleşti,1 kaçtı. MAE1,1403km/sa, bias−0,7463km/sa;8/8 hata[−3,+2] içinde. Sensöre ölçek/eşik uydurulmadı. Kare71/187 ve CADP95/107/120 görüntüleri ayrıca incelendi. Bazı UTFPR kutuları gereğinden geniş; küçük hız denemesi tüm kutu/risk geometrisini doğrulamaz.
- Web'e bağımsız kaynak paneli/JSON/tablo/isteğe bağlı iki işlenmiş video ve ölçülü UTFPR örneği eklendi. Hazır3bölgeli kalibrasyon sadece videoSHA tam eşleşmesinde açılıyor; başka kamera reddediliyor. Kalibrasyon uzunluğu alt sınırı0,5m oldu (önce5m yayımlanmış4,8m'yi engelliyordu). source_dimensions_measured yalnız yayımlanmış kaynakta true; field_measurement_verified false kalır. Şeritler arası koordinat/ofset kanıtlanmadığından bölgeler arasında çiftler karşılaştırılmaz.
- Gerçek Streamlit AppTest normal→UTFPR→normal akışı, hazır koordinatlar, manuel kontrolün kapatılması ve kaynak değişiminde hazır geometri kaldırılması geçti. ui_check.json. Derleme/diff kontrolleri geçti. Ayrıntılı kaynak/lisans/tekrar adımları data/evaluation/public_references/README.md. İlerleme planlama tahmini %97; %100 kabul yok. CADP'nin zaman tabanı ve uygun tanımlı üç tür risk referansları ile zayıf sınıf/kamera başarımı açık.

- Son canlı tarayıcı kontrolü: kapalı Streamlit sunucusu mevcut .venv ile 127.0.0.1:8501 üzerinde yeniden başlatıldı. UTFPR örneği seçildi; RTX2050,30.15FPS,8/9,1.14km/sa ve hazır kalibrasyon checkbox/caption ekranda doğrulandı. browser_check.json; yeni kaynak paneli açık bırakıldı.


### 2026-12-25 — Risk eşiklerinin görüntü ölçeğine göre düzeltilmesi

- OTA'nın iki kamerasındaki 21 olay ve 12 normal kabul edilen bağlam, model çalıştırılmadan önce seçildi. Toplam 33 pencere, 20.888 kaynak kare ve yaklaşık 36,5 dakika. Tam dosyaları indirmek yerine doğrulanmış byte-range ile 154,14 MB önbellek alındı. Kayıt günleri arasındaki boşluklar görüntü sayılmadı.
- Kaynağın tezinde etiketlerin bütün videonun incelemesinden değil, model-sıralı adayların insan incelemesinden geldiği doğrulandı. Bu nedenle kaynak tam incelenmiş bağımsız referans olarak işaretlenmedi. Girdi kutuları/kimlikleri sağlayıcının YOLOv8 tahminleri; sert fren etiketi tamamen durma anlamına gelmiyor; etkileşimde ikinci nesne kimliği yok. Bu sınırlamalar rapora ve arayüze eklendi.
- Sabit piksel eşikleri çözünürlükle değişmiyordu. `risk_pixel_scale` ve `frame_height` ile görüntü tabanlı eşikler 1080p referansına ölçeklendi. Metre cinsinden kalibrasyon eşiği korunuyor. Analiz gerçek kare yüksekliğini üç kurala ve rapora geçiriyor; işlem sürümü güncellendiği için eski sonuç önbelleği yeniden kullanılmıyor.
- Beş çözünürlükteki kontrollü yaklaşma, güvenli geçiş, durma ve ters yön örnekleri aynı kararı verdi. Aynı 33 gerçek pencerede 180p/1080p olay türü, kimlik, zaman ve puan imzaları eşitlendi; önceki 1080p kararları korundu. Bu, koordinat doğruluğudur; risk doğruluğunun arttığı iddia edilmedi.
- Uygulamanın 30 puan eşiği ve zaman IoU≥0,1 ile yaklaşık ölçüm: tehlikeli etkileşim 2 TP / 470 FP / 6 FN; ters yön 0 / 31 / 7; sert fren vekili 0 / 111 / 6. Daha gevşek olay-kesişme tanımı ayrıca raporlandı; onun sonucu ana ölçüm yerine konmadı. Kaynaktaki eksik etiketler nedeniyle FP/P/R/F1 değerleri yaklaşıktır.
- Yerel akış denemesi 7 ters yön olayını yine kaçırdı; eşleşmeyen alarm yalnız 31→30 oldu. Anlamlı iyileşme olmadığı için üretim koduna alınmadı. Tekrar üretme kaydı korunuyor. Kavşaklarda iki görüntü yarısının baskın yönü, izin verilen yol yönünü güvenilir biçimde temsil etmiyor.
- GPU kontrolü: gerçek 251 kare/720p, RTX 2050, 45,67 FPS. Tek motosiklet ID21 ve 37 aday korundu; yeni ölçek bilgisi JSON/MP4 hattından geçti. Kalibrasyonlu 30 kare/1080p aktarımı da geçti. Gerçek Streamlit bileşen kontrolü ve derleme/diff kontrolleri başarılı. Yeni paket, model eğitimi veya CPU model çıkarımı yok.
- Ayrıntılar: `data/evaluation/ota_risk/README.md`, `comparison.json`, `resolution_unit_check.json`. Genel planlama tahmini %97 olarak tutuldu; gerçek risk başarımı yetersiz olduğu için %100 kabul verilmedi.


### 2026-12-25 — Süreli teslim hazırlığı ve kamera yön referansı

- Kullanıcı hedefi kaldırdı, ardından 10 dakika içinde teslim istedi. Yeni araştırma/indirme durduruldu; mevcut sürümün çalıştırma, paketleme ve son kontrolleri tamamlandı. %100 bilimsel kabul iddiası yapılmadı.
- Ayrı normal trafik referansı ile 27 farklı OTA penceresinde ters yön: önceki 0TP/21FP/7FN → modül 4TP/6FP/3FN; yaklaşık F1=0,471. Referans/test zamanları ayrık, risk etiketleri yön vektörü fitinde kullanılmadı. Kaynak kısmi etiketli ve sağlayıcı YOLOv8 girdili; uçtan uca bizim doğruluğumuz değildir.
- direction_reference.py ve isteğe bağlı web akışı eklendi. Mevcut analizden referans JSON oluşturma/indirme; başka kayıtta yükleme; görsel kamera hizalaması; farklı/hareket etmiş kamera reddi; kimlik uzayı kontrolü. Referans yokken önceki davranış korunur. Kullanılan mod, kaynak ve kamera eşleşmesi takip/ana rapora eklenir. Referans değişimi/bozuk dosya eski sonuçları temizler.
- Gerçek Streamlit import/kaldırma ve ayrı export kontrolleri geçti; 30 gerçek karelik GPU analizinde referans rapora aktarıldı. İlk testlerde fixture alanı ve test sırası düzeltildi; son çalışma başarılı. Yapay vektörler yalnız yazılım kontrolüdür.
- baslat.sh mevcut ortam/paket/FFmpeg/GPU kontrol eder, kurulum yapmaz ve çalışan sunucuyu ikinci kez açmaz. Mevcut RTX2050 ve çalışan8501 sunucusu doğrulandı. TESLIM_RAPORU.md ve kaynak kodu/rapor arşivi hazırlandı; video/model/venv/büyük veri dışarıda tutuldu.


### 2026-12-25 — Kullanıcının istediği yaklaşık5dakikalık inceleme

- Canlı Streamlit HTTP200, RTX2050/CUDA erişimi ve üç temel arayüz durumu yeniden kontrol edildi. Derleme/Bash/diff kontrolleri geçti. Teslim ZIP ve başlangıçtaki83dosya hash'i doğrulandı. Yeni eğitim, kurulum veya model doğruluğu ölçümü yapılmadı.
- Geçici oturumda çizgi72→70 değişince imzanın ve eski analiz sonucunun kaldığı yeniden üretildi; bulgu açık bırakıldı. Risk başarımı zayıf; Git'te ana dosyaların çoğu henüz kaydedilmemiş. Kaynak kodu değiştirilmedi.
- INCELEME_2026-12-25.md ve data/evaluation/review_2026_12_25.json kaydedildi. Önceki teslim ZIP'i sabit bırakıldı; yeni inceleme/günlük kaydı paketin dışındadır.


### 2026-12-25 — Kullanıcı için adım adım test kılavuzu

- Mevcut başlatıcı, model dosyaları ve arayüz düğme adları koddan kontrol edildi. KULLANIM_KILAVUZU.md; başlatma, .venv, ilk8sn test, model seçimi/karşılaştırma, çizgiler, yorumlama, indirme, kamera referansı, GPU ve hata bildirim adımlarını açıklar.
- Yeni paket kurulmadı, model analizi/eğitim başlatılmadı. Kaynak kodu ve önceki sabit teslim arşivi değiştirilmedi; kılavuz ayrı dosyadır.


### 2026-12-25 — Ayar/sonuç tutarlılığı ve ters yön hata incelemesi

- Önceki incelemede yeniden üretilen çizgi72→70 eski-sonuç hatası düzeltildi. Video/model/yön referansına ek olarak sayım çizgisi ve A/B noktaları, sol/sağ ayırıcı, yoğunluk aralığı, kayıt başlangıcı ve yol kalibrasyonu etkin ayar imzasına alındı. Ayar değişince eski MP4/rapor/türetilmiş tablolar temizlenir. Yeniden analiz uyarısı başarılı tam analiz tamamlanana kadar görünür. İlk-kare düğmesi ayar kontrolünden sonra çalışır.
- Aynı ayarla analiz tekrar başlatılırken veya işlem hata verirse eski/yarım sonuç artık tamamlanmış gibi gösterilmez. Kullanım kılavuzundaki eski uyarı yeni davranışa göre güncellendi.
- `scripts/verify_settings_invalidation.py`: sekiz ayar değişimi, eski sonucun silinmesi, uyarının kalıcılığı ve değişmeyen ayarda sonucun korunması Streamlit AppTest ile geçti. `data/evaluation/settings_invalidation_check.json`. Gerçek yükleme→RTX2050→251kare→çizgi değişimi akışı `verify_upload_workflow.py` ile tekrar geçti; 46,26 uçtan uca kare/sn bu kısa çalışmanın ölçümüdür, doğruluk metriği değildir. Eski analiz/indirme kontrolleri temizlendi; başka video/yükleme kaldırma/bozuk video denetimleri de geçti.
- Ters yön için dondurulmuş OTA 27 test penceresindeki 3 FN/6 eşleşmeyen alarm `scripts/audit_reference_flow_errors.py` ile olay bazında incelendi. Kaçırılan üç olayın etiketli aralığında destekli karşıt hareket sayıları 0/0/1; birçok hareket referans normal akış yönüyle hizalıydı. Altı eşleşmeyen alarmın dördü kaynak etiketi bulunmayan pencerelerde, ikisi ise etiketli aynı aktörün işaretlenmiş zamanından önce. Kaynak etiketleri kısmi ve YOLOv8 izleri model tahmini olduğundan bunlar kesin fiziksel FP veya yasal yön kanıtı değildir. Test eşiğine göre ayar yapılmadı; 4TP/6FP/3FN tanılaması değişmedi. `data/evaluation/ota_risk/reference_flow_error_audit.json`.
- Web'deki OTA paneli artık isteğe bağlı kamera referansının ayrı 27 pencere sonucunu eski yöntemin yanında gösterir ve hata incelemesi JSON'unu indirir. Streamlit bileşeninde panel/düğme görüldü. Yasal şerit yönü/rota bilgisi ve daha tam insan etiketi olmadan yanlış yönü güvenilir saptama açık iş olarak kalır. Derleme ve `git diff --check` geçti. Yeni paket kurulmadı; genel planlama tahmini %97, bağımsız risk kabulü tamamlanmadı. Önceki teslim ZIP'i sabit tarihî kopyadır; bu kod değişikliklerini içermez.
- Canlı localhost tarayıcısında yeni karşılaştırma ve hata JSON indirme düğmesi görüldü. Gerçek 8 sn/251 kare analiz RTX2050'de tamamlandı (bu tek çalışmada 50,99 uçtan uca kare/sn); çizgi72→71 değişince eski MP4 ve birleşik rapor düğmesi kayboldu, kalıcı uyarı belirdi. Sonra tarayıcıda kullanıcının önceki UTFPR örneği geri seçildi. Olayların sade açıklaması `RISK_TERS_YON_INCELEMESI.md` dosyasına yazıldı.
- `bash baslat.sh` mevcut RTX2050'yi ve çalışan 8501 sunucusunu buldu; kurulum veya ikinci sunucu başlatmadı. İlk teslim ZIP'i korunarak yeni `teslim/trafik_analiz_kaynak_kod_v2.zip` ve SHA256 dosya listesi oluşturuldu. Yeni paket 93 kaynak/rapor dosyası ve bir iç manifest içerir; eski paketin SHA256'sı değişmedi. Video, model ağırlığı, ham veri, sanal ortam ve Git bilgisi pakete alınmadı; ZIP CRC ve tüm kaynak dosyalarının SHA256'ları denetlendi. Risk karşılaştırma tablosundaki uzun ondalıklar üç basamağa indirildi; Streamlit bileşeninde 4/6/3 ve F1 0,471 satırı doğrulandı.
- Ek gerileme kontrolü: `verify_direction_reference.py` geçti. Farklı/hareket eden kamera ve bozuk JSON reddi, kimlik uzayı, gerçek Streamlit içe alma/kaldırma ve 30 gerçek GPU karesinde referans meta verisinin rapora aktarımı korundu. Bu yazılım denemesindeki yapay yönler gerçek risk doğruluğu değildir.


### 2026-12-25 — Örnek analizleri değerlendirme kayıtlarından ayırma

- Kod incelemesinde örnek video analizinin `data/evaluation/traffic_video3_tracking/predictions.json` veya `traffic_video4_tracking` altındaki model-karşılaştırma tahminlerini yeniden yazdığı doğrulandı. Kullanıcının çizgi, model veya kamera referansı ayarlarıyla yaptığı deneme, dondurulmuş ölçüm girdisini sessizce değiştirebiliyordu.
- Örnek analiz tahminleri artık `runs/analyses/<video>/` altında tarih, model, ayar imzası ve benzersiz kimlik içeren ayrı JSON dosyalarına yazılır. `runs/` mevcut `.gitignore` kapsamındadır. Ekrandaki JSON indirme düğmesi korunur. Yüklenen kişisel videoların tahminleri otomatik diske kaydedilmez; yalnız kullanıcının indirme kararıyla alınabilir. README ve kullanım kılavuzu yeni yolu açıklar.
- `scripts/verify_sample_output_isolation.py` iki farklı sayım çizgisiyle gerçek RTX2050/251 kare analizini çalıştırdı. İki ayrı dosya oluştu, altı eski değerlendirme JSON'unun SHA256 değeri değişmedi, JSON indirme düğmesi görüldü. Kanıt `data/evaluation/sample_output_isolation_check.json`. Python derlemesi ve `git diff --check` geçti. Yeni paket kurulmadı.
- Bu, modelin mAP/IDF1/HOTA veya risk F1 değerini artırmaz; ölçümün tekrar üretilebilirliğini korur. Planlama tahmini **%97→%98** olarak güncellendi. Üç risk türünde bağımsız tam etiketler, zayıf motosiklet/kamyon başarımı ve özgün kameranın saha geometrisi hâlâ açıktır; %100 kabul yok.
- `teslim/trafik_analiz_kaynak_kod_v2.zip` güncel kaynak, yeni test ve kanıtla yeniden oluşturuldu (95 dosya + iç manifest); `teslim/paket_manifestosu_v2.json` tüm dosya ve ZIP SHA256 değerlerini taşır. İlk teslim ZIP'i korunmuştur. `runs/` çıktıları ve videolar/model ağırlıkları pakete alınmadı.


### 2026-12-25 — Ters yönde yalnız gözlenmiş hareket kanıtı

- İki görüntü yarısının baskın yönünü kullanan kural, takip boşluklarını dolduran `interpolated=true` kutuları da araç hareketi ve alarm kanıtı olarak sayıyordu. Bu kutular dedektörün gerçekten gördüğü nesneler değildir. Kural artık bu kutuları atlıyor; kamera yön referanslı yöntemde zaten aynı seçicilik vardı. İşleme sürümü değiştirildi; açık oturumdaki eski sonuç yeni kuralın sonucu gibi tutulmaz.
- `verify_wrong_way_observed_only.py` yazılım senaryosunda dört gerçek normal akış izine karşı gerçek gözlenen ters iz alarm verdi; yalnız tahminle doldurulmuş ters iz alarm vermedi. Beş çözünürlükteki eski kural denetimi geçti. Kayıtlı gerçek 251 karelik örnekte önce/sonra ters yön adayları yine ID12 ve ID33; bu örnekte kazanç iddia edilmedi. Gerçek GPU yükleme/tam analiz kontrolü 251 kare ve 37 yapılandırılmış adayla geçti (48,13 FPS, tek koşu).
- OTA'nın 33 penceresi yeniden çalıştırıldı; sağlayıcı izlerinde interpolasyon işareti olmadığından 1080p ters yön ölçümü yine 0TP/31 eşleşmeyen/7FN. İsteğe bağlı kamera referansının ayrı 27 pencere ölçümü de bu değişiklikle yeniden iyileşti diye sunulmadı. Arayüz ters yön açıklaması artık kullanılan yönteme göre değişiyor; her ikisi de yasal yol yönü kanıtı değildir.
- `data/evaluation/wrong_way_observed_only_check.json` yazılım kanıtıdır. Bağımsız gerçek risk etiketleri ve yasal şerit/rota bilgisi açık; planlama tahmini yaklaşık %98 ve %100 kabul verilmedi. Yeni paket kurulmadı, Python derlemesi ve `git diff --check` geçti.
- Güncel v2 kaynak ZIP'i yeni senaryo ve kanıt dosyasıyla yeniden oluşturuldu (97 kaynak dosyası + iç manifest); `teslim/paket_manifestosu_v2.json` arşiv SHA256 değerini içerir.

### 2026-12-25 — Ters yön izindeki uzun görünmezlik boşluğu

- Varsayılan görüntü yarısı kuralında aynı takip kimliği uzun süre kaybolup tekrar göründüğünde aradaki süre iz süresine ekleniyordu. Kimlik başına en uzun kesintisiz gözlem parçası kullanılıyor; 0,5 saniyeyi aşan boşluklar hareket kanıtı sayılmıyor. İşleme sürümü güncellendi; eski analiz sonucu yeni kuralla karıştırılmıyor. Arayüz açıklaması güncellendi.
- Hedefli senaryoda sürekli görünen ters hareket alarm verdi, yalnız tahminle doldurulmuş veya iki kısa parçaya bölünmüş hareket alarm vermedi. Beş görüntü çözünürlüğündeki risk kuralı testi, Python derlemesi ve `git diff --check` geçti.
- OTA'nın aynı 33 penceresinde 1080p varsayılan kural sonucu 0 eşleşen / 31 eşleşmeyen / 7 kaçırılan durumundan 0 / 18 / 7 durumuna geçti. Kaldırılan 13 alarm iki penceredeydi. En uzun parçayı seçmek baskın yön hesabını da değiştirir; bu alarmların gerçek dünyada hatalı olduğu kanıtlanmadı. Kaynak etiketleri kısmi ve yedi etiketli ters yön olayı hâlâ kaçıyor. İsteğe bağlı kamera referansının 4 / 6 / 3 ölçümü ayrı ve değişmedi. Ayrıntı `RISK_TERS_YON_INCELEMESI.md` dosyasında.
- Kısıtlı komut ortamında CUDA aygıt sayısı sıfırdı ve `/dev/nvidia*` görünmedi. Yetkili sistem kontrolünde RTX2050 ve sürücü 580.178.04 görüldü; aynı gerçek Streamlit yükleme/251 kare analiz testi GPU üzerinde geçti (46,41 uçtan uca FPS, tek koşu; 37 yapılandırılmış aday). Sorun GPU kurulumu değil, kısıtlı komut ortamının aygıt erişimiydi. Paket kurulmadı ve CPU üzerinde tam video analizi yapılmadı. Planlama ilerlemesi yaklaşık **%98**; bağımsız risk kabulü açık.

### 2026-12-25 — Risk tablosu kaynak tutarlılığı

- Önceki turdaki ters yön kuralı değişikliğinden sonra `comparison.json` ve 27 pencerelik kamera referansı raporu eski varsayılan yöntemin sayılarını tutuyordu. Temel 33 pencere ölçümüyle karşılaştırma yeniden üretildi. Güncel 33 pencere sonucu 0 eşleşen / 18 eşleşmeyen / 7 kaçırılan. Ayrı 27 pencere varsayılan yöntem sonucu 0 / 21 / 7'den 0 / 15 / 7'ye güncellendi; kamera referansı 4 / 6 / 3 kaldı. Bu iki pencere kümesinin alarm sayıları doğrudan karşılaştırılmaz.
- `compare_ota_risk_pilot.py` artık güncel uygulama SHA256'sına karşı eski temel ölçümü reddeder; eski sonuçların korunduğu varsayımını otomatik olarak doğru yazmaz. Karşılaştırma ve kamera referansı raporları temel ölçüm SHA256'sını taşır. Web arayüzü kaynaklar uyuşmuyorsa eski tabloyu saklayıp yeniden hesaplama uyarısı gösterir.
- Gerçek Streamlit AppTest'te istisna/uyarı olmadan 33 pencere tablosunda 0/18/7, ayrı 27 pencere tablosunda 0/15/7 ve 4/6/3 görüldü. Bu yazılım ve rapor bütünlüğü düzeltmesidir; kaçırılan etiketli olaylar çözülmedi. Planlama ilerlemesi yaklaşık **%98**, bağımsız risk kabulü açık.

### 2026-12-25 — OTA raporlarını tek komutla yenileme

- `scripts/refresh_ota_risk_reports.py` eklendi. Kayıtlı OTA izleri üzerinde sırasıyla güncel 33 pencere risk ölçümü, karşılaştırma, ayrı kamera referansı modülü, tarihsel aday deneyi ve olay incelemesi üretiliyor. Sonunda uygulama ve ölçüm SHA256 zinciri, 33/27 pencere kapsamı ve çözünürlük tutarlılığı denetleniyor. Ham kayıtlar, tarihsel temel/yerel deney veya model ağırlıkları değiştirilmez; kurulum ve GPU çıkarımı yapılmaz.
- Tek komut denendi ve geçti: 33 pencere varsayılan ters yön 0 eşleşen / 18 eşleşmeyen / 7 kaçırılan; ayrı 27 pencere varsayılan 0/15/7, kamera referansı 4/6/3. Bu sayılar eski sonuçlarla aynı doğruluk sınırlamalarına tabidir. İlerleme tahmini yaklaşık **%98** ve bağımsız risk kabulü hâlâ açıktır.
- Tarihsel `baseline_metrics.json` ve `local_flow_metrics.json` dosyalarının SHA256 değerleri önceki teslim paketiyle aynı kaldı. Streamlit AppTest'te güncel 0/18/7 ve 4/6/3 tabloları uyarı/istisna olmadan görüldü. Python derlemesi ve `git diff --check` geçti. v2 kaynak ZIP'i yeni tek-komut betiğiyle 98 dosya + iç manifest olarak yeniden oluşturuldu.
- Ayrı geçersiz-kaynak kontrolünde uygulama dosyası değişmiş gibi verildi; karşılaştırma betiği eski temel ölçümü reddedip yeniden hesaplama istedi. Gerçek kaynak ve rapor dosyaları bu kontrol için değiştirilmedi.

### 2026-12-25 — Bağımsız çatışma verisi taraması: ROCO

- [ROCO resmî örnek kümesi](https://github.com/michigan-traffic-lab/ROCO) bulundu ve mevcut dosyalarda olmadığı kontrol edildikten sonra 25 MB ZIP `data/raw/ROCO.zip` altına indirildi. ZIP CRC ve SHA256 denetlendi; ham ZIP `.gitignore` kapsamına alındı, kaynak teslim paketine eklenmedi.
- `scripts/audit_roco_source.py` ile doğrudan ZIP içinde 101 çatışma etiketi, 101 eşleşen olay klasörü ve 8.080 yörünge JSON karesi doğrulandı. 98 etiket yakın tehlike (severity 1), üçü kaza (severity 2); 10 satırda araç çiftinin en az bir ID'si boş. Yayımlanan CSV açıklamasındaki zaman kayması sütunu dosyada yok; kare JSON'ları çıplak liste yerine `fusion` alanında. Kanıt `data/evaluation/roco_source_audit.json`.
- Bu seçilmiş olay örneği eksiksiz normal zaman aralıkları veya video görüntü kutuları içermiyor. Bu nedenle uygulamanın nesne tespiti/takibi ve üç risk türünün bağımsız precision/recall/F1 kabulünü kapatmaz. Şimdilik kaynak uygunluk denetimi tamamlandı; planlama tahmini yaklaşık **%98**.

### 2026-12-25 — Düşük FPS ve ROCO yakınlaşma pilotu

- Yakınlaşma sürekliliğinin üç gerçek gözlemi 0,5 saniyelik kare penceresine sığdırma koşulu 2,5 FPS'te matematiksel olarak imkânsızdı. Uygulama kuralı ve olay bölümü çıkarımı düşük FPS'te en az iki kare aralığına izin verecek şekilde düzeltildi; işleme sürümü değiştirildi. 2,5 FPS yazılım senaryosunda sürekli yaklaşan çift bulundu, yanal olarak ayrık güvenli çift elendi; beş çözünürlüklü önceki risk testi ve tür bazlı risk değerlendirmesi geçti. Video 4 FPS altındaysa web ve JSON raporu kısa olayların kaçabileceğini bildirir.
- ROCO'nun 101 etiketli olayından 91'inde çift kimliği var, 89 çift olay anı ±5 saniyede en az üç ortak karede görülüyor. Resmî enlem/boylam yörüngeleri yerel metre düzlemine aktarıldı; video kutuları olmadığı için araç eni 1,8 m varsayıldı. 89 çiftin 33'ünde ham geometrik aday, 13'ünde en az bir kare puan ≥30 vardı; üç karelik onay penceresine ulaşan ve olay anı ±2/±5 saniyede eşleşen çift **0**. Eşikler bu pozitif örneğe göre değiştirilmedi. Ayrıntı `ROCO_YAKINLASMA_INCELEMESI.md` ve `data/evaluation/roco_conflict_sensitivity.json`.
- ROCO seçilmiş pozitif olaylardır, eksiksiz normal aralıklar ve video kutuları yoktur; bu 0/89 uygulamanın bağımsız video recall değeri veya precision/F1 değildir. Güncel OTA 33/27 pencere raporları uygulama ve `risk_events.py` SHA256 zinciriyle yeniden üretildi; yüksek FPS sonuçları değişmedi. Gerçek RTX2050 Streamlit yükleme/251 kare kontrolü geçti (48,11 uçtan uca FPS, tek koşu; 37 aday). Planlama tahmini yaklaşık **%98** ve nihai risk kabulü açık.
- Birleşik JSON raporu 2,5 FPS için düşük kare hızı uyarısını, 30 FPS için boş değeri verdi; Python derlemesi ve paket denetimiyle birlikte son kontrol tamamlandı. Yeni paket kurulmadı.

### 2026-12-25 — Risk yer gerçeği için 10 dakikalık kaynak ve video incelemesi

- Risk precision/recall/F1 kabulünün birinci veri engeli için Roundabout-TAU, OTA, ROCO, CADP, Crosswalk, FETV ve Street Scene etiket anlamları karşılaştırıldı. Kaynaklar ayrı yararlı tanılamalar sağlıyor; üç türün aynı tanımlarla nesne kimliği, olay süresi ve tüm normal zamanlarını birlikte sağlamıyor. `RISK_REFERANS_KAPSAMI.md` kaydedildi.
- Gerçek `traffic_video4.mp4` (31,296667 sn; SHA256 `69c01154202fdfc4d722cd8109f4bf7065c92a10aec59952062586e8eb3f78b7`) işlenmemiş görüntü olarak 10 seyrek zamanda tarandı. Yoğun, iki yönlü akış izlendi; kısa olayları dışlamak için yeterli olmayan bu tarama tam negatif etiket sayılmadı.
- Dört bitişik aralıklı kör inceleme paketi `data/evaluation/risk_review_queue_2026_12_25.json` içinde oluşturuldu. Hiçbir aralık tamamlandı işaretlenmedi, gerçek olay/olaysız etiket uydurulmadı ve bağımsız risk P/R/F1 hesaplanmadı. Yüzde tahmini yaklaşık **%98**; kabul engeli devam ediyor. Yeni paket/model kurulmadı.

### 2026-12-25 — Risk doğrulaması darboğazının kök nedeni

- Yerel Roundabout-TAU test verisinin A=8/8, C=19/19, B=0/10, D=0/5 olduğu doğrulandı. Önceki 31,3 saniyelik yoğun trafik videosu açık pozitif olay sağlamıyordu. Resmî B/D etiketlerinin de doğrudan ters yön/ani durma anlamına gelmediği, kısa açıklamalar üzerinden denetlendi.
- Resmî açıklamasında açık ters yön hareketi bulunan `no4_cat23_sev4.mp4` (9,8 sn) HTTP aralığıyla indirildi; kaynak SHA256 ve kategori kaydı tutuldu. Video örnek kareleri açıldı. Tam nesne/zaman etiketine dönüştürülmedi, F1 iddia edilmedi.
- Nedenler ve en kısa tür bazlı kör inceleme yolu `RISK_DARBOGAZ_ANALIZI.md` içinde belgelendi. Yüzde yaklaşık **%98**, kabul açık.

### 2026-12-25 — Teslim önceliklerini gözden geçirme

- Kullanıcı için teslim öncelikleri hazırlanırken `KABUL_KONTROL_LISTESI.md` içindeki risk notunun başarı ölçütleri Markdown tablosunu böldüğü fark edilip tablonun altına taşındı. Teslim raporuna son resmî yanlış yön klibi ve kök neden incelemesi eklendi. Bu belge düzeltmesi model başarımını değiştirmedi.

### 2026-12-26 — Gerçek video çıkışı ve motosiklet çözünürlüğü

- Canlı Streamlit tarayıcısında `traffic_video4.mp4` 938 kare boyunca RTX2050 ile işlendi; tek koşuda 32,82 uçtan uca kare/sn. İşlenmiş MP4 ve birleşik JSON indirildi. 27. saniyedeki motosiklet sürücüsünün 640 px sonuçta yaya göründüğü ham/işlenmiş kare karşılaştırmasıyla doğrulandı.
- Aynı karede mevcut YOLO26s tam görüntü 640 px yalnız kişiyi, 1280 px ise kişiye ek motosikleti buldu. Web arayüzüne isteğe bağlı **tüm nesneleri 1280 px'te ara** modu eklendi; ayar değişince eski sonuç temizlenir, rapor ve takip JSON'u giriş boyutunu kaydeder. Yalnız-yaya ikinci geçişiyle aynı anda seçilemez. Varsayılan 640 px ve zorunlu GPU korunur.
- Gerçek videonun 26–28. saniyelik 60 kare kesiti GPU'da iki modda işlendi. Hedef bölgede 640 px: 0 motosiklet/28 yaya karesi, 20,42 kare/sn; 1280 px: 36 motosiklet/0 yaya karesi, 17,51 kare/sn (son doğrulama koşusu). 1280 px kutulu MP4'te sürücü `moto` olarak gözle görüldü. Kanıt `data/evaluation/full_resolution_motorcycle_check.json`; kısa kesit tüm kameralar için mAP veya IDF1 kanıtı değildir.
- 31 saniyelik varsayılan analizde 236 yakınlaşma bölümü ve 2 ani durma adayı var. Etiketli tehlike yer-gerçeği olmadığından bunların doğruluğu onaylanmadı; risk kabulü açık. OTA raporları yeni uygulama SHA256'sıyla tek komutta yenilendi; 33 pencerede ters yön 0 eşleşen / 18 eşleşmeyen / 7 kaçırılan, ayrı referanslı 27 pencerede 4 / 6 / 3 değişmedi. Yeni paket/model kurulmadı. Planlama ilerlemesi yaklaşık **%98**; %100 kabul iddia edilmedi.
- Ek tam-video denemesi: aynı 31 saniyelik 938 kare 1280 px ile RTX2050'de 17,59 uçtan uca kare/sn işlendi. 26–28. saniyede hedef bölgede motosiklet 34 kare, yaya 0 kare; 27. saniye kutulu çıktı gözle denetlendi. Yakınlaşma adayları 640 px'teki 236'dan 1280 px'te 359'a çıktı. Doğrulanmış tehlike etiketi olmadığından bu artış kazanım sayılmaz; yüksek çözünürlük varsayılan yapılmadı.

### 2026-12-26 — İlk iki açık maddeye 15 dakikalık odaklı çalışma

- **1: motosiklet/kamyon takibi.** Aynı 31 saniyelik 938 kare gerçek trafik videosunun kayıtlı YOLO26s 640 px tahminleri, yeni YOLO26s 1280 px ve RT-DETR-L 640 px GPU çalıştırmaları karşılaştırıldı. Sürücü bölgesinde sırasıyla 0, 34, 47 motosiklet karesi; 640 px sürümünde 32 yaya karesi görüldü. Kamyon etiketli kareler 3.848 / 5.034 / 16.534; yakınlaşma bölümleri 236 / 359 / 736. RT-DETR-L'nin artan kutuları yer-gerçeği olmadan kazanım sayılmadı; YOLO1280 seçimlik kaldı. Yeniden üretilebilir özet `data/evaluation/real_video_three_mode_diagnostic.json`. Sabit kamera motosiklet/kamyon IDF1/HOTA için eksiksiz bağımsız iz etiketleri hâlâ yok.
- **2: risk yer-gerçeği.** Resmî açıklaması ters yön olan 9,8 saniyelik klip gerçek Streamlit/GPU hattında 48 kare işlendi. İşaretli araç 34 kare izlendi ama alarm çıkmadı. Sağ görüntü yarısının baskın yön uzlaşması %60 (<%70); 1280 px'te %50 ve yine alarm yok. İki-yarı yöntemi döner kavşakta karar veremiyor. Arayüz ve birleşik rapora karar kapsamı uyarısı eklendi; gerçek AppTest'te doğrulandı. Tek klip açıklaması tüm olay türleri için nesne/zaman etiketleri olmadığından bağımsız P/R/F1 hâlâ ölçülemez. Ayrıntı `RISK_DARBOGAZ_ANALIZI.md` ve `data/evaluation/roundabout_tau/wrongway_app_diagnostic.json`.
- Veri aramasında Fisheye-DETRAC sabit kamera MOT etiketleri bulundu; `Bike` sınıfı bisiklet, scooter ve motosikleti birlikte içerdiğinden proje motosiklet sınıfına doğrudan eşlenemez. RoundaboutHD 8,08 GB ve sınıf ayrımı henüz doğrulanmadı. Bu kaynaklar sonucu değiştirmedi; yeni büyük veri veya paket indirilmedi. Planlama ilerlemesi yaklaşık **%98**, maddeler 1 ve 2 kabul açısından açık.
- Son gerileme kontrolleri: tür bazlı risk değerlendirme yazılım testi, yalnız gözlenmiş ters yön kanıtı testi, Python derlemesi ve `git diff --check` geçti. Gerçek Streamlit yükleme/GPU testi 251 kare, RTX2050, 45,79 uçtan uca kare/sn; video değiştirme/kaldırma/ayar değiştirmede eski sonucu temizledi, bozuk girdiyi reddetti. OTA 33/27 pencere raporları güncel uygulama SHA256'sıyla yeniden üretildi; sonuçlar 0/18/7 ve 4/6/3 olarak kaldı. Bunlar bağımsız risk başarımı artışı değildir.

### 2026-12-26 — İlk iki maddenin ölçülebilir pilotu

- **Takip:** Gerçek `traffic_video4.mp4` videosunun bilinen zor 26,6–27,8 saniye sahnesinde 7 kare, 1 motosiklet ve 1 kamyon ham görüntüden elle etiketlendi. Video SHA256 ve model tahmin SHA256 değerleri saklandı. Aynı ROI ve karelerde YOLO26s 640 motosiklet IDF1/HOTA=0/0, kamyon=0,9333/0,7470; YOLO26s 1280 motosiklet=0,7143/0,5082, kamyon=1,0000/0,8149; RT-DETR-L 640 motosiklet=0,7500/0,4581, kamyon=0,8750/0,7002. 1280 motoru bu sahnede kurtarıyor ama bu dar ve seçilmiş iki izden genel kabul çıkarılamaz. `scripts/evaluate_manual_traffic_tracking_pilot.py`, `data/evaluation/traffic_video4_tracking_manual_pilot/`.
- **Risk:** Kaynak Roundabout-TAU test klibinin 159/159 karesi tarandı; C ve geniş [1,3] saniye kaynağına göre kırmızı araç + öndeki beyaz SUV için tek inceleyicili yaklaşma pilotu kuruldu. Gerçek uygulama 159 kareyi RTX2050'de 32,57 uçtan uca FPS ile işledi. Yakınlaşma adayları 0,9–1,8 saniye/52 puan ve 8,8–9,6 saniye/55 puan. Varsayılan eşik60: 0TP/0FP/1FN, recall0, precision tanımsız, F1=0. Aynı klipte eşik30: 1TP/1FP/0FN, precision0,5/recall1/F1=0,667. Olay dışı aday daha yüksek puanlı olduğundan hiçbir sabit eşik bu ikisini ayıramaz; risk puanının ayrıştırma gücü geliştirilmeli. Eşik düşürülmedi: tek pozitif klibe ayar yapmak sahte alarmı da açıyor. Kaynak etiketi üretilmiş ve olay sınırı kaba; bu nihai üç-tür risk kabulü değil. `scripts/evaluate_roundabout_nearmiss_pilot.py`, `data/evaluation/roundabout_tau/nearmiss_pilot.json`.
- Önceki gerçek ters yön klibinde izlenen hedefin alarm vermemesi devam ediyor. Ani durma için eşdeğer, doğrulanmış pozitif/normal referans yok. Web'de yeni pilot tabloları gösterilir; kullanıcıya dar kapsamı açıklanır. Varsayılan analiz parametreleri değişmedi. Kalan: daha geniş sabit kamera motosiklet/kamyon kimlik etiketleri ve ikinci gözden geçirme; üç risk türünde eksiksiz nesne/zaman pozitif-negatif referans. Planlama tahmini **%98** korunuyor; başarı metriği değil.
- Her iki pilot tekrar çalıştırıldı; Python derlemesi ve `git diff --check` geçti. AppTest iki yeni bölüm ve kapsam uyarılarını istisnasız yükledi. Kısıtlı komut ortamı GPU'yu göstermediği için AppTest'in hazır GPU erişim uyarısı bekleniyordu; önceki gerçek RTX2050 video koşuları bu oturumun GPU kanıtıdır. OTA 33/27 pencere tabloları güncel uygulama SHA256'sı ile yeniden üretildi; aynı 0/18/7 ve 4/6/3 sayıları korundu. Yeni paket ve model kurulmadı.

### 2026-12-27 — Hazır risk veri kümesiyle bitirme olanağı

- OTA, AI City Challenge 2021 Track 4 ve TADBench'in yayımlanmış etiket kapsamı yeniden denetlendi. OTA üç hedefe en yakın sabit-kamera kaynağı; ancak sert fren ≠ ani durma, adaylarla sınırlı etiketler ≠ tüm videoda kesin normal/olay referansı. AI City olay zamanı verir fakat yalnız kaza/duran araç ve nesne-çift ID'si yok; TADBench kaza/normal videolarıdır. Tek veri kümesi indirilerek üç türün bağımsız nesne/zaman P/R/F1 kabulü tamamlandı iddiası yapılamaz. Kısa kaynak karşılaştırması `RISK_REFERANS_KAPSAMI.md` dosyasına işlendi. Model, paket ve uygulama değiştirilmedi; genel planlama yüzdesi artırılmadı.

### 2026-12-27 — Eski risk notlarının gereksiz sarı uyarısı

- Kullanıcı ekranındaki 2 eşleşmeyen notun kaydedilmiş değeri `Belirsiz` çıktı; bu notlar zaten precision/recall/F1 hesabına alınmıyordu. Arayüz bu yüzden büyük sarı uyarı göstermemeli. Uyarı yalnız yeni adaylarla eşleşmeyen **kesin** `Tehlikeli yakınlaşma` / `Tehlikeli değil` etiketleri için bırakıldı; eski kayıtlar silinmedi.
- Eski yalnız-video-SHA etiketlerinin farklı YOLO görüntü boyutuna otomatik taşınması engellendi; eski notlar yalnız özgün YOLO26s/640 ayarında yükleniyor. Bu değişiklik risk algoritmasını veya kaydedilmiş referans dosyalarını değiştirmiyor.

### 2026-12-28 — Canlı kamera kaynağı önceliği

- Canlı MOBESE takibi için ilk kaynak olarak Tokat Atatürk Köprüsü seçildi. Oynatıcıda belediyenin doğrudan HLS akışı görüldü. Mevcut FFmpeg ile 1920×1080, 25 FPS olarak bildirilen yayından 12 kare çözüldü. Bu kontrol bağlantıyı ve görüntü okumayı kapsıyor. Uygulama entegrasyonu, GPU üzerinde canlı takip hızı ve yayın gecikmesi henüz ölçülmedi.

### 2026-12-28 — Dört rapor düzeni ve canlı kamera takibi

- Ana ekranda trafik özeti, risk analizi, MIO-TCD model karşılaştırması ve birleşik rapor bırakıldı. Yoğunluk grafiklerinin tekrar tabloları ve ayrı analiz indirmeleri kaldırıldı. MP4 ve kamera/etiket ayar dosyalarının indirme seçenekleri kullanım akışında kaldı.
- Canlı kaynak seçimine hazır Tokat Atatürk Köprüsü ve özel HTTPS HLS adresi eklendi. YOLO26s ve ByteTrack CUDA aygıtında çalışıyor. En yeni çözülen kare işleniyor. Yaya, otomobil, motosiklet, otobüs, kamyon, bisiklet, kedi, kuş ve köpek için son karede görünen ve sanal çizgiyi bir kez geçen takip kimlikleri ayrı sayılıyor. Minibüs için ayrı model etiketi gerekiyor. Durdurunca canlı oturumun JSON özeti indirilebiliyor.
- Gerçek Tokat ve RTX 2050 kontrolü: 960×540 analiz görüntüsünde 110 alınan kareden 59'u işlendi, 51'i atlandı. Kısa koşu 13,5 işlenen kare/sn verdi. Son kullanılan karede 2 otomobil ve 2 yaya vardı. Geçiş sayacı 2 otomobil gösterdi. Durdurma, çalışan işin kapanması ve JSON indirme düğmesi Streamlit AppTest ile doğrulandı. Bu koşu 25 kare/sn kaynağın her karesine yetişmedi. Yayın gecikmesi, minibüs modeli, canlı risk renkleri ve sol/sağ bölge sayaçları sonraki adımlarda.

### 2026-12-28 — Görüntü kaynağı menüsü

- Menüde yoğun kavşak örneği, bilgisayardan yükleme ve canlı MOBESE bırakıldı. 8 saniyelik kavşak ile UTFPR örneği menüden çıkarıldı, kaynak dosyaları saklandı. Kalan örneğin analiz kayıtları aynı klasöre yazılıyor.
- Python derlemesi ve Streamlit AppTest ile üç seçeneğin listelendiği, örnek videonun doğru açıldığı, dosya yükleme alanının ve kamera seçiminin göründüğü kontrol edildi.

- Kullanıcı isteğiyle son örnek video da menüden kaldırıldı. Bilgisayardan yükleme varsayılan seçenek oldu, canlı MOBESE ikinci seçenek olarak kaldı. Streamlit AppTest iki seçeneği ve açtıkları ekranları doğruladı.

- Canlı MOBESE menüde ilk sıraya alındı. Varsayılan dosya yükleme seçimi korundu. Menü sırası ve varsayılan seçim AppTest ile doğrulandı.

### 2026-12-28 — Canlı yol bölgeleri ve risk adayları

- Sol ve sağ yol alanı kamera başına kaydedilen üst/alt kenar ve ayırıcı noktalarıyla çiziliyor. Çizgiyi geçen kimlik bir kez ve kesiştiği bölgede sayılıyor. Bölge dışında kalan nesneler ayrı gösteriliyor.
- Canlı yakınlaşma kırmızı, ani durma turuncu, ters yön mor kutu ve yazıyla gösteriliyor. Devam eden aday bir kez sayılıyor. İki taraflı yakınlaşma iki nesneyi işaretliyor ve yalnız İki taraf sütununu artırıyor. Ters yön her taraf için izinli yön girildikten sonra değerlendiriliyor. JSON oturumun bölge ayarlarını, sayaçlarını ve son 50 risk adayını içeriyor.
- Yapay hareketlerle üç olay türü, çift kutusu, sayaç tekilleştirme, sol/sağ geçiş ve kameraya özel kayıt kontrol edildi. Tokat RTX 2050 canlı AppTest'te 15 kare işlendi; iki bölge tablosu, risk sayaçları ve durdurma sonrası rapor açıldı. Gerçek olay doğruluğu ve uzun yayın performansı teslim testine kalıyor.

- Canlı kamera seçilirken çalışan Streamlit oturumunun eski sınıfı bellekte tutması, yeni yol profiliyle parametre uyuşmazlığına yol açtı. Sürüm kontrolü eski sınıfı güncelliyor ve kaynak ayarını yeniden başlatıyor. Eski sınıfla açılan AppTest yeni sınıfa geçti, ikinci bağlantı denemesinde RTX 2050 üzerinden Tokat karesi alındı. Streamlit yerel adreste yeniden başlatıldı.

### 2026-12-28 — YOLO26s + ByteTrack ve minibüs hazırlığı

- Beşiktaş Akçam Caddesi'nin ham yayınından 960×540 boyutunda, 2 saniye aralıklı 8 kare alındı. Görüntüler eğitim dışı ayrıldı. İlk ve son karede aynı iki minibüs ile karşılaştırma için bir belediye otobüsü ve bir otomobil elle kutulandı. Referanslar ve kare özetleri `data/evaluation/minibus_besiktas_pilot/reference.json` içinde.
- RTX 2050 başlangıç ölçümünde mevcut YOLO26s iki fiziksel minibüsü her iki karede de iyi konumladı (IoU 0,918–0,934). Birini otomobil, diğerini kamyon diye sınıflandırdı. Otobüs ve otomobil örneklerinin dört kutu eşleşmesi doğru sınıfta. Sekiz seçilmiş kutu, tek kamera ve tek inceleyici ile yapılan bu ölçüm tam mAP, takip veya FPS testi değildir. Tekrar betiği `scripts/evaluate_minibus_besiktas_pilot.py`; rapor `data/evaluation/minibus_besiktas_pilot/baseline.json`.
- Yerel MIO-TCD iş vanı ve UA-DETRAC van etiketleri doğrudan minibüs yapılmadı. Ayrı minibüs sınıfı sunan Rear-View Vehicle Object Detection Dataset (DOI 10.17632/9bg9326x7j.2) incelendi; arşiv indirmesi HTTP 403 verdi. İzmir Yüksek Teknoloji Enstitüsünün minicab/van veri kaynağı farklı kamera geometrisi nedeniyle aday olarak kaldı. Yeni model eğitimi için Beşiktaş dışından doğrulanmış minibüs ve benzer araç etiketleri gerekiyor.

### 2026-12-28 — Minibüs modelinin ilk eğitimi ve karşılaştırması

- Mendeley Data'nın resmî toplu indirmesiyle Rear-View Vehicle Object Detection Dataset v2 açıldı (10.17632/9bg9326x7j.2, CC BY 4.0; özgün kaynak THESIS1, Back Camera New). Yayımlanan etiketlerde 47 minibüs kutusu, 19 özgün kare ve 5 kayıt bulundu. Birkaç minibüs örneği görsel kontrolünde araca takılı kamera açısı, küçüklük ve örtülme görüldü.
- Kaynak bölümleri aynı kayıttan kareler paylaştığı için pilotu kayıt bazında ayırdım. 387 eğitim ve 339 doğrulama görüntüsü var; eğitimde 43 minibüs kutusu/17 özgün kare, doğrulamada 4 kutu/2 özgün kare. Beşiktaş eğitim dışında. `rear_view_preparation.json`.
- RTX 2050 üzerinde 320 px, 3 epoch YOLO26s eğitimi tamamlandı. Ayrı kaynak doğrulamasında minibüs recall 0, AP@50 0,000228. Beşiktaş'taki iki minibüsün dört kutusunda aday `van` dedi; iki otobüs kutusunu eşleştiremedi. Temel model aynı minibüsleri otomobil/kamyon diye sınıflandırmıştı. Aday canlı uygulamaya alınmadı. `training_result.json` ve `rear_view_candidate.json`. Bu dar pilot sonrası çalışma farklı sabit kameralardan net minibüs ve benzer van/otobüs etiketlerine odaklanacak.

### 2026-12-28 — Sabit kamera minibüs veri toplama

- Eğitim dışındaki Beşiktaş karelerine dokunulmadan Tokat Atatürk Köprüsü (12 kare) ve İstanbul Harem Otogarı'ndan (10 + 16 kare) ham örnek alındı; görüntülerin dosya özetleri Beşiktaş referansıyla karşılaştırıldı ve eşleşmedi. Stadyum sayfası kontrolde Atatürk Köprüsü ile aynı akışı verdi, ayrı kaynak sayılmadı.
- 38 kare görsel olarak tarandı. 11 farklı araç için seçilmiş kutular elle girildi: 1 yolcu minibüsü, 5 panelvan, 3 otobüs, 1 kamyon ve 1 otomobil. Harem'deki kesik kadrajlı minibüs ikinci örnek alımında da aynı park konumundaydı; tek araç sayıldı. `data/evaluation/minibus_besiktas_pilot/fixed_camera_labels.json`. Kareler yerel `data/training/minibus/fixed_camera/` altında.
- Sadece seçili nesneler kutulandı. Tam görüntüler YOLO dedektörü eğitimi için bitmiş etiket sayılmadı. Bağımsız sabit kamera minibüs örneği sayısı yetersiz olduğu için ikinci eğitim bu kayıtlarla başlatılmadı. Dosya bütünlüğü, kutu sınırları ve Beşiktaş ayrımı doğrulandı.

### 2026-12-28 — Minibüs ayırma adaylarının sabit görüntü testi

- MIO-TCD'nin özgün `work_van` kutularından seçilen yolcu minibüsü ve panelvanlar görüntüden ayrı etiketlendi. Eğitim 46 minibüs ve 201 karşılaştırma kutusu; MIO doğrulama 9 minibüs ve 54 karşılaştırma kutusu. Bunlar kutu adetleri, tekil fiziksel araç sayısı değildir. MIO'nun proje bölümü dosya ve birebir içerik özetine göre ayrıldı; kamera kimliği bilinmiyor. Kaynak: `data/evaluation/minibus_besiktas_pilot/mio_crop_reference.json`. Beşiktaş ve Harem/Tokat örnekleri eğitimde veya eşik seçiminde kullanılmadı.
- Donmuş YOLO26s özellikleriyle iki minibüs sınıflandırıcısı RTX 2050'de denendi. Daha derin aday, MIO doğrulamasında hatalı minibüs alarmı görülmeyen seçili eşikte 9 pozitiften 3'ünü buldu. Beşiktaş'ın 4 referans kutusunu ve Harem'deki 1 kutuyu kaçırdı. `refiner_result.json`, `refiner_deep_result.json`.
- İkinci YOLO26s ağını yalnız araç kutularında minibüs bulacak şekilde 8 epoch eğittim. 63 MIO doğrulama kutusunda taranan eşikler arasında hem yanlış alarm vermeyen hem gerçek minibüs bulan eşik yoktu. Beşiktaş belediye otobüsüne 0,290, gerçek minibüslere 0,082–0,184 puan verdi. `crop_detector_result.json`. Adaylar canlı uygulamaya alınmadı. Tamamlanma engeli, özellikle Beşiktaş'a benzeyen farklı sabit kameralarda daha fazla açık yolcu minibüsü örneği ve panelvan/otobüs ayrımını kapsayan etiketler.

### 2026-12-28 — Proje temizliği

- Çağrılmayan eski karşılaştırma ve tanılama panellerine ait 12 işlev kaldırıldı. Eski örnek menüsüne özel çıktı testi Çöp Kutusu'na taşındı. Kullanılmaya devam eden yükleme, kamera yönü ve UTFPR kontrolleri güncel dosya yükleme akışına uyarlandı.
- 137.747 girdisinin açılmış kopyasıyla byte düzeyinde eşleştiği doğrulanan MIO-TCD arşivi, iç arşiviyle aynı olan minibüs dış ZIP'i, 9 eğitim ara ağırlığı ve 10 birebir aynı analiz kopyası Çöp Kutusu'na taşındı. Minibüs kaynak CSV'si ayrı korundu. Kullanılan ağırlıklar, en iyi/son deneme ağırlıkları, tekil analizler ve eğitim etiketleri saklandı.
- İki görüntü kaynağı, MIO-TCD tablosu, UTFPR kalibrasyonunun yalnız doğru yüklemeye uygulanması ve paket dosya listesi kontrol edildi. Toplam 22 dosya / 4.775.595.636 bayt proje dışına taşındı.

### 2026-12-28 — Canlı yayın ekranı, kamera yönetimi ve yönlü sayım

- Canlı MOBESE ve Tokat varsayılan kaynak oldu. Video üzerinde şerit geçişleri, risk türleri, son üç aday ve kaynak/GPU/işlenen FPS gösteriliyor. Sayaç katmanı kenar çubuğundan gizlenebiliyor.
- HTTPS HLS kameraları adla kaydediliyor ve düzenlenebiliyor. FFmpeg bağlantısı kesilince yeniden deneniyor. Aynı oturumda geçiş/risk toplamları korunuyor ve yeni takip kimlikleri veriliyor.
- Sayım çizgisi, yol kenarları, ayırıcı ve izinli yönler gerçek kamera karesi üstünde sürgülerle önizleniyor. Çizginin iki yanında kısa süreli titreşime karşı tampon ve süre kontrolü var. Yukarı/aşağı geçişler ayrı, iki taraflı risk tek olay sayılıyor.
- Kod derleme, Streamlit kaynak menüsü, kamera ayarı kaydı, titreşim, iki yönlü geçiş ve iki taraflı risk için kısa kontroller geçti. RTX 2050 üzerinden Tokat kaynağında canlı kareler işlendi ve video üstü paneller oluşturuldu.
- Streamlit kontrolünde Tokat yayınının video katmanı ve yol önizlemesi oluştu. Elle bağlantı yenilenince aynı GPU oturumunda işlenen kare sayısı 16'dan 24'e çıktı ve sayaçlar geri gitmedi.

### 2026-12-28 — Risk geçmişi ve otomatik video analizi

- Canlı risk adaylarına şerit, takip kimlikleri, başlangıç, son görüldüğü an, bitiş ve durum eklendi. Devam eden ortak risk tek sayaç kaydı oluşturuyor. Canlı oturumdaki son 1.000 aday ayrıntılı gösteriliyor, sayaçlar bunun ötesini de içeriyor.
- Dosya seçimi GPU analizini otomatik başlatıyor. Arka plan işi işlenen kareyi ve yüzdeyi yayımlıyor. Analiz durdurulabiliyor, tamamlandığında turkuaz/mor şerit çizgileriyle birlikte renkli risk çerçeveleri ve takip kutuları MP4 çıktısına yazılıyor. Ayar değişirse güncel ayarla yeni analiz çalışıyor.
- İki JSON raporunda ortak dört grup kullanılıyor: tespit ve takip, geçiş ve yön, yoğunluk, risk olayları. Canlı yoğunluk işlenmiş karelerde görülen motorlu araç ortalaması olarak veriliyor.
- RTX 2050 üzerinde gerçek trafik kaydından 4 saniyelik kliple otomatik başlama, durdurma, yeniden başlama, önizleme ve indirme denendi. FFprobe çıktısı H.264, 60 kare ve 4 saniye. Risk başlangıcı/bitişi, ortak olayın tek sayılması, bağlantı kopunca olayın kapanması ve üç uyarı rengi kontrollü örneklerle doğrulandı.

### 2026-12-28 — Minibüs/panelvan pilotu ve prototip teslim kontrolü

- RTX 2050'de YOLO26s özellikleri üzerinde beş sınıflı kutu sınıflandırıcısı eğitildi. Eğitimde 46 minibüs, 96 panelvan ve 105 kontrol kutusu kullanıldı. Ayrı sabit kamera örneğinde minibüs 0/5, panelvan 2/5. Canlıya alınmadı. Karşılaştırma ve referans kutuları `data/evaluation/minibus_besiktas_pilot/minibus_panelvan_refiner.json` dosyasına yazıldı.
- Aynı 60 karede YOLO26s 48,44, RT-DETR-L 13,02 uçtan uca FPS. Tokat RTX 2050 kontrolünde bağlantı yenilendi, kare sayısı 283'ten 403'e, geçiş toplamı 0'dan 5'e çıktı. Beş sınıflı MIO mAP@50, takip ölçümleri ve kısmi risk sonuçları `SON_DOGRULAMA.md` içinde toplandı.
- Canlı kamera ve otomatik yükleme adımları kılavuza geçirildi. Prototip paketinin kapsamı kaynak, başlatıcı ve seçili ölçüm kanıtlarıdır. Minibüs/panelvan kabulü ve bağımsız üç tür risk metriği açık.
- Ek Tokat testinde FFmpeg okuyucusu kontrollü kapatıldı. Otomatik yeniden bağlantıda 916. kareden 922. kareye ilerlenirken birikmiş 1 geçiş korundu. DhakaAI'de 80 eğitim XML'inde 2 karede 3 minibüs etiketi bulundu. Van/minivan sınıflarının panelvan eşdeğerliği doğrulanmadı.

### 2026-12-28 — Risk yönü ve dış kaynak etiket denetimi

- Ham 8,37 saniyelik kavşak videosu incelendi. Baskın görüntü-yarısı yönü gümüş aracın olağan şerit izini ters yön olarak işaretliyordu. Dosyada yön referansı yokken bu kural artık alarm üretmiyor ve uygulama yön referansı istiyor. RTX 2050'de 251 kare işlendi; önceki 2 aday yerine referans yok durumu raporlandı. Yakınlaşma hattı çalıştı. Bu kontrol ters yön duyarlılık ölçümü değildir.
- DhakaAI örnekleminden 38 araç kutusu incelendi. Yolcu aracı içeren `van` etiketi doğrudan panelvan olamaz. BIT-Vehicle resmî adrese erişilemedi; NSVD'nin etiketleri bu ayrımı ayrı vermiyor. Yeni sınıflar canlıya alınmadı. Üç risk türü için eksiksiz nesne/zaman referansı ve iki araç türü için temsil edici eğitim ve kabul verisi açık.
- Aynı dosya, aynı görüntüye ait yazılım test yön referansıyla da 251 kare işlendi. Yapılandırılmış yön analizi çalıştı. Fixture bir gerçek olay doğruluk ölçümü değildir.

### 2026-12-28 — Video üstü sayaçların görsel düzeni

- Canlı paneller küçültüldü. Daha saydam zemin, okunaklı metin ve hizalı Sol/Sağ sütunları kullanılıyor. Geçiş tablosunda görülen veya daha önce geçişi sayılmış sınıflar yer alıyor. En altta tek genel geçiş toplamı var.
- Risk tablosu olay olduğunda açılıyor. İki tarafı etkileyen olay tek sayılıyor ve genel toplama bir kez ekleniyor. Gerçek trafik karesinde kontrollü sayaç verisiyle yerleşim görsel olarak incelendi. Boş durum, dinamik sınıflar ve görüntü merkezinin açık kalması doğrulandı.

### 2026-12-28 — Canlı sayaçların tarayıcı katmanı

- Sayaç metni ve kutuları video piksellerinden ayrıldı. Streamlit, kamera karesi üstünde gerçek HTML tabloları gösteriyor. Sol/Sağ sütunları hizalı, metin tarayıcı çözünürlüğünde çiziliyor.
- 1280 piksel genişlikte Chrome önizlemesi görsel olarak kontrol edildi. RTX 2050 ile Tokat yayını işlendi ve sayaç katmanının görünmesi/gizlenmesi Streamlit akışında doğrulandı.

### 2026-12-28 — Canlı nesne kutuları SVG katmanı

- Canlı nesne çerçeveleri, takip ID etiketleri ve renkli risk çerçeveleri tarayıcıda SVG olarak çiziliyor. Aynı video karesi ve tespitleri birlikte gönderiliyor. Sayaç düğmesi sadece sayaç kartlarını gizliyor.
- Chrome önizlemesinde Streamlit HTML temizleyicisinden geçen SVG çizimi ve üç risk rengi incelendi. Tokat RTX 2050 yayını üzerinden SVG kutuları, takip etiketleri ve sayaç düğmesi doğrulandı.

### 2026-12-28 — Canlı gece filtresi ve 720p yayın görünümü

- Tokat yayınının kaynak boyutu 1920×1080 ölçüldü. Yayın görüntüsü menüsüne 960×540 ve 1280×720 seçenekleri eklendi. 720p analiz kutuları, sayım ve risk kurallarının 960×540 referans koordinatlarına ölçekleniyor.
- Gece filtresi gölgeleri hafifçe açıyor, yerel kontrastı kontrollü artırıyor ve parlak bölgeleri koruyor. Aynı 125 Tokat gece karesinde, 720p işleme girdisi ve 640 model boyutuyla RTX 2050 kısa takip karşılaştırması yapıldı. %30 güven üzeri otomobil iz gözlemleri orijinalde 49, filtreli girdide 45; işleme 75,98 ve 54,71 FPS. Bunlar kare bazında gözlem sayıları, gerçek araç adedi veya doğruluk ölçüsü değil. Beş örnek karede belirgin bir yeni uzak araç kazanımı görülmedi.
- Gece filtresi bu sonuçla yalnız görüntüye uygulanıyor. Gerçek yayında düğmenin aynı GPU takip oturumunda güncellenmesi ve çözünürlük ayarıyla 720p görüntünün açılması doğrulandı.

### 2026-12-28 — Canlı raporların indirme akışı

- Canlı ekranın altındaki trafik, risk, yoğunluk ve olay geçmişi tabloları kaldırıldı. Canlı nesne kutuları ve video üstündeki sayaçlar yayın sırasında gösteriliyor. Model karşılaştırması dosya yükleme ekranında erişilebilir.
- Canlı takibi durdurunca sayfanın altında birleşik JSON indirme düğmesi çıkıyor. Dört rapor grubu ve son oturum sayaçları dosyada yer alıyor.

### 2026-12-28 — Canlı kamera için otomatik yol önerisi

- Son araç izlerinden ekranda yukarı/aşağı giden iki ayrık akış bulunuyor. Yeterli iz olan düz yol kesiminde kenarlar, ayırıcı ve sayım çizgisi öneriliyor. İzler yetersiz veya akışlar çakışıyorsa mevcut ayar korunuyor. Öneri önizleniyor, sürgülere aktarılıyor ve ayrı kaydetme adımıyla kamera profiline yazılıyor. İzinli yön değerleri araçların gözlenen akışından değiştirilmiyor.
- İki yönlü gerçek trafik kaydında sayım çizgisi görüntü yüksekliğinin %72'sinde, sol 41 ve sağ 50 takip iziyle önerildi. Kısa kavşak klibi yetersiz kanıt nedeniyle öneri üretmedi. Streamlit'te önizleme, sürgülere aktarma ve geçici kamera profiline kaydetme doğrulandı.

### 2026-12-28 — Dosya yükleme ekranının sadeleştirilmesi

- Dosya yükleme ekranında ana akış tek video önizlemesi, otomatik analiz durumu ve bitince kutulu video ile birleşik rapor indirmesinden oluşuyor. Trafik, yön, yoğunluk ve risk sonuçları indirilen JSON'da bulunuyor. Model, sayım çizgisi ve kamera referansı ayarları sol menüde. Etiketleme ve bilimsel karşılaştırma ayrı doğrulama seçeneğinden açılıyor.
- RTX 2050 üzerinde gerçek trafik klibinde otomatik başlama, tek oynatıcı, iki indirme düğmesi, doğrulama araçlarının açılıp kapanması ve dosya kaldırıldığında sonuçların temizlenmesi doğrulandı.

### 2026-12-28 — Beşiktaş canlı motosiklet takibi

- Beşiktaş Akçam Caddesi kamera listesine eklendi. Bu kaynakta 1280×720 görüntü, 960 px model girişi ve uzak motosiklet modu varsayılan. Mod, düşük güvenli kutuların eşlemesini puan çarpanı olmadan ByteTrack ile yapıyor.
- Bir motosiklet daha önce güvenli biçimde saptandıysa ve aynı takipte uyumlu sürücü hareketi sürüyorsa kısa süre aynı motosiklet kimliği korunuyor. Tahminle tamamlanan kutular geçişe, risk hareket kanıtına veya yol kalibrasyonuna eklenmiyor. İlgisiz yayanın sınıfı ve süre sınırı kontrollü örnekte doğrulandı.
- Beşiktaş'ın aynı gece kesitinde bir motosikletin 36 karesi incelendi. Önce 19 kare yaya, 17 kare kutusuz. Sonra 8 doğrudan motosiklet, 20 destekli motosiklet takibi, 1 yaya ve 7 kutusuz. Bu tek geçişteki kare sayıları, genel doğruluk metriği değildir. Kanıt `data/evaluation/besiktas_live_motorcycle_check.json` dosyasında.

### 2026-12-28 — Yüklenen videoda sayaçlı MP4 ve sade bekleme ekranı

- Analiz sürerken ana ekranda yalnız hazırlık mesajı gösteriliyor. Sonuçta tek işlenmiş video oynatıcısı ve yanında MP4 ile birleşik JSON indirmeleri var. Ayar ve durdurma seçenekleri sol menüde.
- Sol/sağ geçiş sayaçları çizgi geçildiği karede, risk adayı sayaçları olayın başlangıç karesinde artıyor. İki tarafı ilgilendiren olay bir defa toplamda sayılıyor. Sayaç çizimleri indirilen MP4'e işleniyor.
- RTX 2050'de gerçek kavşak videosu 251 kare H.264 olarak üretildi. Başlangıç ve son karelerde sayaç artışı görsel olarak doğrulandı. Son geçiş toplamı dört, JSON geçiş dökümü sol üç ve sağ bir. Ana ekranda hazırlık mesajı, tek sonuç videosu ve iki indirme kontrolü doğrulandı.

### 2026-12-28 — Dosya analiz yüzdesi

- Hazırlık ekranına tek ilerleme çubuğu eklendi. Yüzde tespit ve takip, ek yaya geçişi varsa bu aşama ve işaretli MP4 oluşturma adımları boyunca ilerliyor. Sonuç hazır olduğunda çubuğun yerini video alıyor. RTX 2050 ile gerçek kavşak videosunda artan yüzde ve sonuç ekranına geçiş doğrulandı.

### Yaya ve motosiklet ayrıntı modu

- Dosya yüklemede YOLO26s için ayrıntılı yaya ve motosiklet modu varsayılan oldu. Tam görüntü 1280 piksel model girişinde işleniyor. Ek geçiş iki örtüşen görüntü bölgesinde küçük yayaları arıyor ve sonuçları tekrarları bastırarak tek takip akışında birleştiriyor. Zayıf kutular kabul edilmeden önce aynı izde birden çok gerçek gözlem aranıyor.
- 938 karelik yoğun trafik videosu RTX 2050'de yaklaşık 80 saniyede işlendi. Seçili bir yayada IoU≥0,50 eşleşmesi 0/8'den 6/8'e, seçili motosiklette 0/7'den 5/7'ye çıktı. Motosikletin yedi referans karesinin tamamında aynı kimlikle kutu vardı; son iki kutu IoU koşulunu karşılamadı. Yayada iki kare kaçtı ve iz iki kimliğe bölündü. Bu sayılar bütün görüntüdeki yanlış alarm oranını ölçmüyor. `data/evaluation/small_road_users_enhanced_check.json`.
- Canlı akışta çok küçük yaya kutuları, ardışık gözlemler desteklediğinde gösteriliyor. Tek karelik küçük kutunun görünmemesi ve Beşiktaş GPU canlı akışının açılması doğrulandı.

### 2026-12-29 — Tokat panolarındaki kamyon yanlış tespitleri

- Kullanıcının Tokat karesinden bina ayrıntıları ve iki sabit pano bölgesi çıkarıldı. Canlı görüntü bu kamera açısıyla eşleştiğinde ve kamyon kutusunun büyük kısmı pano yüzeyine oturduğunda tespit kutu, sayaç ve risk hesabına girmiyor. Görünüm değiştiğinde eşleşme yeniden aranıyor.
- Referans karede her iki pano, iki komşu kamyon kutusu ve küçük kamera kayması ile filtre doğrulandı. Canlı Tokat yayınında kamera başka açıdaydı. RTX 2050 kare işleme ve tespit çizimi çalıştı. Panoların görüldüğü açıya canlı geçiş bu denemede yakalanmadı.

### 2026-12-29 — Tokat ATM ve para yükleme kulübesi

- Tokat kamerasının ikinci açısına ayrı görsel referans, para yükleme kulübesi ve ATM bölgeleri eklendi. Bu açı doğrulandığında sabit yapıların üstüne oturan kamyon kutuları sayaç ve risk hesabından önce eleniyor.
- Kullanıcı görüntüsünde 540p ve 720p çözünürlükte iki yapıyı temsil eden test kutuları elendi. Yoldaki ve kaldırım kenarındaki komşu test kutuları korundu. Önceki pano referansı ve açı değiştiğinde filtrenin kapanması da kontrol edildi. Canlı kayıt sırasında kamera bu yeni açıya dönmedi.

### 2026-12-29 — Sol ve sağ sayım çizgisi uzunluğu

- Canlı yol ayarlarına sol ve sağ sayım çizgisi için bağımsız %5–%100 sürgüleri eklendi. Çizgiler orta ayırıcıdan yol kenarlarına doğru uzuyor. Şerit bölgelerinin sınırları ve risk kapsamı ayrı kalıyor. Geçiş sayımı yalnızca çizilen kısımlarda yapılır.
- Streamlit önizleme ve kamera profiline kaydetme, eski profilde %100 varsayılanı ve kısaltılan kesimin dışındaki geçişlerin sayılmaması doğrulandı.

### 2026-12-29 — Sayım çizgilerini görüntü üzerinde elle hizalama

- Sol ve sağ sayım çizgilerinin dört ucu kamera önizlemesinde sürüklenebiliyor. Hassas konum için X/Y girişleri var. Çizgiler bağımsız konum ve eğimde kaydediliyor; refüj aralığı boş bırakılabiliyor.
- Sayım eğik çizgilerin görünen kesimiyle kesişen izlere göre çalışıyor. İki çizginin ortak ucunda geçiş bir kez sayılıyor. Chrome'da sürükleme ve geçici kamera profiline kaydetme, ayrıca sol/sağ geçişleri ve refüjün dışarıda kalması kontrol edildi.

### 2026-12-29 — Sayım çizgileri panelinin sadeleştirilmesi

- Panelde sol ve sağ çizgilerin uçlarını ayarlayan iki çift tutamaçlı sürgü, sürüklenebilir kamera önizlemesi ve kaydetme düğmesi var. Otomatik yol önerisi, ek yol sınırı sürgüleri ve izinli yön kontrolleri panelden çıkarıldı. Kaydedilmiş yol bölgesi ve izinli yön ayarları çizgi kaydı sırasında korunuyor.
- Streamlit'te iki sürgüyle ayrı uç konumlarının kaydı ve Chrome'da sürüklenen ucun kayda yansıması doğrulandı.

### 2026-12-29 — Beyaz yol sınırları ve renkli sayım çizgileri düzenleyicisi

- Canlı kamera panelinde iki düzenleme seçeneği var. Beyaz çizgilerin sol sınırı, orta ayırıcısı ve sağ sınırı kamera görüntüsünden taşınıyor. Üstteki veya alttaki tutamacın dikey hareketi sıranın yüksekliğini değiştiriyor. Turkuaz ve mavi sayım çizgilerinin iki ucu bağımsız sürüklenebiliyor.
- İki düzenleme aynı kamera profiline kaydediliyor. Chrome'da iki tür çizgi sürüklendi, mod değiştirildi ve iki değişikliğin de kayda yansıdığı doğrulandı. Beyaz ayırıcı değişikliği bölge sınıflandırmasını etkilerken kaydedilen renkli çizgi koordinatları korundu.

### 2026-12-29 — Gündüz ve gece yaya ve motosiklet takibi ön ölçümü

- YOLO26s + ByteTrack, RTX 2050 üzerinde MOT17 ve VisDrone MOT etiketleriyle ölçüldü. Canlı ayarlar etiketli kayıt karelerinden yeniden oynatıldı. Standart ve ayrıntılı mod için doğru kutular, kaçırılanlar, yanlış sınıflar, ID değişimleri, IDF1 ve HOTA rapora kaydedildi.
- Canlı ayrıntılı ayarda gündüz yaya eşleşmesi 5.312'den 8.005'e, gece yaya eşleşmesi 1.307'den 3.380'e çıktı. Gece yaya IDF1 değeri 0,1567'den 0,3288'e yükselirken eşleşmeyen yaya kutusu 317'den 1.211'e, ID değişimi 98'den 205'e çıktı.
- Gece motosiklette canlı ayrıntılı ayar 778 referans kutusundan 28'ini doğru eşleştirdi, 75'ini yaya olarak işaretledi. Ham YOLO aşaması 33 doğru kutu verdi ve ByteTrack çıkışında 19 eşleşme kaldı. İkinci gündüz drone sekansında iki canlı ayarda da 1.066 motosiklet kutusuyla doğru eşleşme kurulamadı.
- İlk dosya ölçümünde JPG adları değiştikçe ByteTrack'in sıfırlandığı saptandı. Denetim aracı ardışık karelerde takip durumunu koruyacak şekilde düzeltildi. Düzeltilen gündüz dosya ölçümünde yaya eşleşmesi standart ayarda 3.929, ayrıntılı ayarda 8.314 oldu. Canlı mod yeni model örneğiyle her sekansı başından beri tek bir akış olarak işliyordu.
- İlk ölçüm tamamlandı. Uygulama ağırlıkları ve çalışma ayarları bu adımda değişmedi. Sabit MOBESE kayıtlarında geniş gündüz/gece kabul ölçümü açık. Ayrıntılar [ölçüm raporunda](data/evaluation/road_user_day_night/README.md).

### 2026-12-29 — Özel GitHub deposu için kaynak kod hazırlığı

- Uygulama, başlatıcı, bağımlılıklar, takip ayarları, yerleşik kameraların yol profilleri, kullanım belgeleri ve seçili ölçüm raporları ilk GitHub sürümü için hazırlandı.
- Ham videolar, model ağırlıkları, sanal ortam, kişisel kamera listesi ve yerel teslim çıktıları Git dışında tutuldu. Yeni kopyada gerekli model ağırlıklarının nasıl edinileceği README'ye eklendi.
