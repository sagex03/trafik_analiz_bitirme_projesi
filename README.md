# Trafik Analiz Sistemi

**Hızlı açılış:** proje klasöründe `bash baslat.sh` çalıştırın, ardından
http://127.0.0.1:8501/ adresini açın. Mevcut ortam/GPU kontrol edilir; otomatik
kurulum yapılmaz. Güncel teslim kapsamı ve açık noktalar [teslim raporundadır](TESLIM_RAPORU.md).

**Yeni kamera yön referansı:** normal trafik kaydını analiz ettikten sonra sonuç
bölümünden referans JSON'u oluşturup indirin. Aynı kameranın yeni kaydında
“Kamera yön referansı kullan” bölümüne yükleyin. Kamera görünümü eşleşmezse
analiz için referans reddedilir; kaldırarak önceki yönteme dönebilirsiniz.

Başka bilgisayarda `.venv` yoksa önce `python3 --version` ile Python'u kontrol
edin, ardından `python3 -m venv .venv` çalıştırın. Paketleri kurmadan önce
`.venv/bin/python -m pip show streamlit torch torchvision ultralytics` ile
mevcut durumu kontrol edin; eksikler için `requirements.txt` kullanılır.
Listelenen PyTorch sürümü CUDA13.0 içindir; başka donanımda GPU/sürücü uyumu
ayrıca kontrol edilmelidir.

GitHub'dan alınan kopyada model ağırlıkları ve ham videolar ayrı edinilir.
Paketleri kurduktan sonra canlı takip için Ultralytics YOLO26s ağırlığını proje
köküne `yolo26s.pt` adıyla yerleştirin. Dosya analizinde RT-DETR-L seçeneğini
kullanacaksanız `rtdetr-l.pt` ağırlığını da aynı klasöre koyun. Ultralytics
paketi ile bu ağırlıkları indirmek için proje klasöründe çalıştırın:

```bash
.venv/bin/python -c 'from ultralytics import YOLO; YOLO("yolo26s.pt")'
```

İsteğe bağlı RT-DETR-L ağırlığı için:

```bash
.venv/bin/python -c 'from ultralytics import RTDETR; RTDETR("rtdetr-l.pt")'
```

İlk açılışta kaynak olarak canlı MOBESE seçilir. Kayıtlı video kullanmak için
**Bilgisayarımdan yükle** seçeneğini açıp kendi video dosyanızı seçin.

Bu proje, trafik videosu yüklenebilen ve analiz sonuçlarını web arayüzünde gösteren bir uygulamadır. Geliştirme küçük parçalara ayrılır; tamamlanan adımlar [proje günlüğünde](PROJE_GUNLUGU.md) tutulur.

Özelliklerin ve başarı ölçütlerinin mevcut kanıtlarını, açık kalan kabul maddelerini [kabul kontrol listesinde](KABUL_KONTROL_LISTESI.md) görebilirsiniz.

## Uygulamayı açma

### Sanal ortamı etkinleştirerek (önerilen)

Terminalde sırasıyla şu komutları çalıştırın:

```bash
cd "/home/ghost/Documents/Sunumlarim_Odevlerim/Donem_1_Sinif_4/BilgisayarUygulamalariI-II/trafik_analiz"
source .venv/bin/activate
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Komut satırının başında `(.venv)` görünmesi sanal ortamın etkin olduğunu gösterir. Uygulamayı tarayıcıda `http://127.0.0.1:8501/` adresinden açın. Durdurmak için Streamlit'in çalıştığı terminalde `Ctrl+C`, sanal ortamdan çıkmak için ardından `deactivate` yazın.

### Sanal ortamı etkinleştirmeden

Proje klasöründe şu komut aynı mevcut sanal ortamı kullanır:

```bash
.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Gerekli Python paketleri `requirements.txt` dosyasında listelenir. Paket kurmadan önce `.venv` içinde kurulu olup olmadığını kontrol edin:

```bash
.venv/bin/python -m pip show streamlit ultralytics torch torchvision
```

Eksikse paketleri proje sanal ortamına kurun:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Video süresi, çözünürlük ve kare hızını göstermek için FFmpeg içindeki `ffprobe` aracı kullanılır. Kurulu olup olmadığını kontrol etmek için `ffprobe -version` komutunu çalıştırın. Araç yoksa kurulum yapmadan önce işletim sisteminize uygun seçeneği birlikte belirleyin.

Uygulamadaki **Nesne tespit modeli** listesinden YOLO26s veya RT-DETR-L seçebilirsiniz. Her iki model de ilk kare ve tam video analizinde aynı takip/rapor akışını kullanır; model değişince önceki modelin sonuçları ve elle risk etiketleri karışmaması için ayrılır. RTX 2050 üzerindeki train kalibrasyon örneğinde YOLO26s, RT-DETR-L'den daha yüksek risk olayı F1'i ve yaklaşık 4,3 kat daha yüksek örnek-kare hızını verdi; bu klip/olay ölçümüdür, nesne tespit mAP'i veya nesne çifti risk doğruluğu değildir. RT-DETR-L'yi aynı videoda denemek daha uzun sürebilir. Uygulama varsayılan olarak `data/raw/traffic_video4.mp4` yoğun kavşak örneğini açar; isterseniz önceki kısa örneği de seçebilirsiniz. Kaynak ve lisans notları `data/README.md` içindedir. Yeni örneğin özgün kaynağı henüz doğrulanmamıştır. İsterseniz arayüzden kendi MP4/MOV/AVI videonuzu seçebilirsiniz.

Dosya seçilince analiz otomatik başlar. ByteTrack kimlikleri kareler arasında eşleştirir. Uygulama modeli 640 piksel giriş boyutuyla çalıştırır. Aynı MIO-TCD holdout'unda YOLO26s’in 1280 piksel ölçümü beş sınıfın tümünde daha düşük AP/F1 verdiği için varsayılan 640 olarak belirlendi; kullanıcı videolarında farklı sonuçlar görülebilir. Takip için %1 güvene kadar aday alınsa da videoda gösterim ayrıca süzülür: küçük araç kutuları için %30 güven aranır; en az 3 karede ortalama %25 güven varsa %12 eşiği uygulanır. 110 pikselden küçük uzaktaki yaya kutuları daha sıkı süzülür: en az 3 karede ortalama güven %50 olmalı; bu şart yoksa yalnızca %65 ve üstü tekil tespit gösterilir. Daha büyük kutular için eşik %15'tir. Aynı iz motosiklet ve yaya arasında kararsızsa gizlenir; iz sınıfı tüm video boyunca sabitlenir. Bu seçicilik belirsiz uzaktaki nesneleri azaltabilir ama gerçek küçük nesneleri de kaçırabilir. Kısmen kapanan yaya için iki kararlı izin arasında en az iki kare zayıf kutu aynı hareket yolunu desteklerse izler birleştirilir ve ara kutular aynı ID ile tamamlanır. Bu kestirim, yakındaki başka bir yayayla hatalı eşleşebilir. Motosikletin yanında konumca uyumlu sürücü/yolcu kutusu motosikletle birleştirilir; motosiklet izinin başlamasından önceki veya 75 kareye kadar kaybolduğu bölgedeki kişi kutuları moto izinin hareketiyle ilişkilendirilir. Her yeni analizde ByteTrack temiz başlatılır; ekranda ID’ler ardışık numaralanır. Sayım çizgisi varsayılan olarak görüntü yüksekliğinin %72’sindedir. Yatay çizgi uygun değilse **Sayım çizgisini iki uçtan hizala** seçeneğini açın; ilk kare önizlemesinde A ve B noktalarının x/y koordinatlarını değiştirerek çizgiyi yol akışına göre hizalayın. A, B’nin solunda kalmalıdır. Videoda turkuaz/mor çizgi iki sayım bölgesini gösterir; kesişimin yönü de A-B çizgisine göre raporlanır. Her takip ID’si bir analizde en fazla bir kez sayılır. Sayım çizgisi ve sol/sağ ayırıcı ayarları birleşik JSON raporuna kaydedilir. ID sayıları yer gerçeği sayımı değildir. Kısa `traffic_video3.mp4` kavşak örneğinde A=(180,440), B=(1080,500) ayarı 251 kareyi RTX 2050’de 18,57 kare/sn işledi ve iki otomobil geçişi raporladı. Bu bir hat doğrulama denemesidir. Kaynak video tespit kutuları kapalıyken 0,5 saniye aralıklarla gözden geçirildi; iki olası geçiş komşu karelerden elle incelendi ve bu çizgide aynı iki araç olayı gözlendi. Sınırlı görsel audit tahminle 2/2 eşleşti; tek 8 saniyelik örnek, seyrek görsel tarama ve kör olmayan olay incelemesi nedeniyle genellenebilir doğruluk ölçümü değildir. Yeniden üretme betiği [`evaluate_traffic_video3_count_line_audit.py`](scripts/evaluate_traffic_video3_count_line_audit.py), audit sonucu [`traffic_video3_count_line_manual_audit.json`](data/evaluation/traffic_video3_count_line_manual_audit.json) ve ham tahmin [`traffic_video3_custom_count_line_diagnostic.json`](data/evaluation/traffic_video3_custom_count_line_diagnostic.json) dosyalarındadır. Uygulama takip JSON’unu indirir; yeni örnek analizlerinin tahminleri `runs/analyses/traffic_video3/` veya `runs/analyses/traffic_video4/` altında ayrı dosyalara kaydedilir. `data/evaluation/` içindeki dondurulmuş karşılaştırma tahminleri arayüz analizleriyle değiştirilmez. `scripts/evaluate_tracking_sample.py` etiketli karelerden IDF1 ve HOTA hesaplar; iki sahnedeki küçük pilotlar ve sınırları takip değerlendirme README dosyalarında açıklanır. Bu örnekte motosiklet+sürücü tek nesne sayılarak seçilmiş 9 karede pilot IDF1=1,00 ve HOTA=0,757 ölçüldü; küçük ve tek sınıflı örnek proje geneli başarı değildir. Tam çok sınıflı takip metriği UA-DETRAC ile ölçüldü; yaya IDF1/HOTA ölçümleri MOT17 sahnelerinde ayrıca yer alır. Verilerin kapsamı ve eksikleri kabul kontrol listesinde açıklanmıştır. Uygulama ekranındaki donanım satırı bu son çalıştırmada NVIDIA GeForce RTX 2050 gösterdi; sınırlı komut oturumunda ise `nvidia-smi` sürücüye erişemedi. GPU durumu için uygulama ekranındaki gerçek analiz bilgisini esas alın.


Yoğunluk raporunda videonun geçen süresi 10 saniye, 30 saniye, 1 dakika, 5 dakika, 15 dakika veya 1 saatlik aralıklara ayrılır. Her aralıkta otomobil, kamyon, otobüs ve motosikletin kare başına ortalama görünme sayısı sınıflara göre gösterilir. Ayrıca görüntüdeki ayarlanabilir dikey ayırıcıya göre sol ve sağ tarafların ortalama yoğunluğu ayrı bir grafikte ve tabloda raporlanır. Bu ayırma görüntü koordinatına dayanır; perspektifli yollarda gerçek şerit geometrisini tam olarak temsil etmeyebilir. Ölçümler aynı anda görüntüde bulunan araç yoğunluğuna yaklaşık göstergelerdir; geçen araçların tekil sayısı veya doğruluk metriği değildir.

**Kayıt başlangıç tarih ve saatini biliyorum** kutusu her yoğunluk aralığında kullanılabilir. Kameranın kayda başladığı yerel tarihi ve saati girerseniz saatlik risk grafiği gerçek saate hizalanır; yoğunluk için bir saatlik aralık seçildiğinde yoğunluk da 13:00–14:00 gibi gerçek saat dilimlerine hizalanır. Girilen zaman video üst yazısından otomatik okunmaz; doğru saat bilgisini kullanıcının vermesi gerekir. Saat bilgisi girilmezse gruplama video başlangıcından itibaren geçen süreye göre yapılır. Risk bölümündeki saatlik çubuk grafik yakınlaşma, ani durma ve ters yön adaylarını ayrı renklerle başlangıç saatinde sayar. Yakınlaşma bulunmasa da diğer iki tür gösterilir. Aynı araç farklı tür veya zamanlarda tekrar sayılabilir; bu, tekil araç ya da doğrulanmış tehlike sayısı değildir. Birleşik JSON raporunda türlere göre saatlik adetler ve analizde kullanılan kayıt başlangıç saati bulunur. Tam liste “Tüm yakınlaşma bölümlerini indir (JSON)” düğmesinden ve birleşik analiz raporundan alınır. Çift/zaman değerlendirme yöntemi [risk ölçüm protokolünde](data/evaluation/PAIR_RISK_PROTOCOL.md) açıklanır. Video bilgilerinin altındaki **Tüm videodan bağımsız risk olayı etiketle** bölümü, modelin kaçırdığı olaylar dahil referans çift/zaman etiketlerini taslak veya tam inceleme beyanıyla kaydeder ve JSON olarak indirir. Analiz sonrasında **Bağımsız etiketlerle risk precision / recall / F1** bölümü takip ID’lerini referans nesnelere eşleyerek tüm incelenen aralık için ölçüm yapar; sonuç birleşik rapora eklenir.

Analiz özeti, takip kimliklerinin görüntü içindeki yönünü ve yaklaşık hareketini de listeler. Hareket değeri piksel/sn cinsindendir; kamera perspektifi ve kalibrasyon olmadan gerçek hız (km/sa) olarak yorumlanamaz. Bu tablo risk puanlamasına hazırlık verisidir; tek başına tehlikeli olay tespiti değildir.

Tam video analizinde araç izi önce görüntü düzleminde hareket ederken kısa bir aralıkta belirgin biçimde yavaşlarsa **ani durma adayı** listelenir. Hız eşikleri kutu yüksekliğine göre ölçeklenir ve hareketin hem öncesi hem sonrası birden fazla kareyle desteklenmelidir. Trafik ışığı, kuyruk veya tespit kutusu titremesi de bu duruma yol açabileceğinden bu kayıtlar acil fren/kaza doğrulaması değildir.

**Ters yön hareketi adayı**, görüntünün sol ve sağ yarısındaki kararlı araç izlerinden ortak akış yönü çıkarılarak belirlenir. Bölgedeki en az dört izden en az %70'i aynı yöne gitmeli; aday iz bu yöne en az %75 karşı hareket etmeli ve en az 0,8 saniye izlenmelidir. Bölge, kullanıcının şerit ayırıcısı ayarıyla ayrılır. Bu yöntem kamera/yol kalibrasyonu değildir; kavşaklardaki farklı dönüş yönleri sonucu bastırabilir veya yanlış aday oluşturabilir. Boş sonuç, ters yön aracı kesinlikle yok demek değildir.

Tam video analizi tamamlandığında **Birleşik analiz raporunu indir (JSON)** düğmesi; video bilgilerini, seçili modelin tespit/takip özetini, geçişleri, zaman ve sol/sağ yoğunluğunu, hareket özetini, ani durma adaylarını, risk adaylarını ve elle verilen risk etiketlerini tek dosyada sunar. Raporda mAP@50, IDF1/HOTA ve risk precision/recall/F1 ölçülmediyse bunun nedeni açıkça belirtilir. Varsayılan 31 saniyelik örnek videoda YOLO26s ve RT-DETR-L; 640 piksel giriş ve %25 güven eşiğiyle RTX 2050 üzerinde ham çıkarım hızı/kutu adedi açısından karşılaştırıldı. YOLO26s 75,78, RT-DETR-L 17,54 kare/sn işledi. Uygulamanın tam analiz akışı aynı 938 karelik videoda altı kez ölçüldü: **15,96, 16,24, 15,92, 16,96, 17,77 ve 17,25 uçtan uca kare/sn** (ortalama **16,68**). Ölçüm takip, özet hesabı ve MP4 kodlamasını içerir; dosya yükleme ve tarayıcı oynatmasını içermez. Beş küçük kesitte her sınıf kendi kapsamıyla ölçüldü; sınıf AP50 değerleri 1,00 görünse de bu ortak kapsamlı bir mAP değildir ve yalnızca 10 nesne içerir. %25 güven eşiğinde motosiklette YOLO26s F1 0,67, RT-DETR-L 1,00; kamyonda RT-DETR-L F1 0,57 çıktı. Örnekler kolay seçildiğinden bu skorlar proje başarısı/genellenebilir doğruluk sayılmaz. Bu sınıf-özel sonuçlar şimdi uygulamada ayrı bir **Trafik videosunda sınıf-özel dedektör pilotu** panelinde, ortak mAP olmadığı açıkça belirtilerek gösterilir.

Bu küçük metrik örneğinin kapsamı ve yeniden üretme adımları [`data/evaluation/traffic_video4_sample/README.md`](data/evaluation/traffic_video4_sample/README.md) dosyasındadır. Aynı iki kesitte otomobil+otobüs için iki-sınıf mAP@50 her iki modelde 1,00 çıktı; bu altküme 6 nesneyle sınırlı ve kolay seçilmiştir. Diğer üç sınıf farklı kesitlerde ölçülür; tüm hedef sınıfları kapsayan proje mAP'i ve farklı sahnelerden test kümesi hâlâ eksiktir.

Yakınlaşma tablosu, takip edilen iki nesnenin göreli hareketinden 3 saniyeye kadar olası en yakınlaşma zamanını hesaplar; kalibrasyon kapalıyken kutu yüksekliğine göre normalize edilmiş görüntü düzlemini, kalibrasyon açıkken yaklaşık yol düzlemini kullanır. 0–100 arası puan yaklaşık bir skordur; olasılık yüzdesi değildir. En yüksek puanlı 20 takip çifti listelenir. Çiftin kullanıcı ayırıcısına göre aynı görüntü tarafında mı yoksa iki tarafında mı olduğu da görünür; bu, fiziksel şerit/medyan doğrulaması yerine geçmez ve adayları otomatik elemez. Son 0,3 saniyede kutuların üst üste geldiği kare sayısı ve en yüksek IoU da gösterilir; yüksek örtüşme çift ID şüphesi yaratabilir ama gerçek yakınlaşma da olabilir, bu yüzden tek başına tehlike kararı değildir. Kalibrasyon yapılmamış veya ölçüler yaklaşık girilmişse gerçek mesafe ve fiziksel hız güvenilir kabul edilemez; nesne-çifti yer-gerçeği etiketi olmadan risk precision/recall/F1 ölçülmüş sayılmaz.

İsteğe bağlı **Risk analizi için bu kameranın yol perspektifini kalibre et** ayarı, ilk video karesinde 1–4 düz yol bölgesi tanımlamaya izin verir. Her bölgenin dört köşesini (uzak-sol, uzak-sağ, yakın-sağ, yakın-sol) ve yaklaşık metre ölçülerini girin. Sol-sağ genişliği 1–2 veya 4–3 noktaları arasındaki, uzak-yakın uzunluğu ise bu iki kenar arasındaki mesafedir. Risk adaylarını seçilen bölgelerin içinde tutar ve kutuların alt-orta noktalarını o bölgeye ait yaklaşık yol düzlemine dönüştürür; sayım ve şerit yoğunluğu hesabını değiştirmez. Ayrı bölgelerdeki araç çiftleri farklı koordinat düzlemlerinde olabilecekleri için karşılaştırılmaz; bir takip izi ilk girdiği bölgede kalır. Gerçek yol ölçüsü girilmeli; ölçü tahmini doğrudan ölçeği etkiler. Eğri yol, eğimli/bozuk zemin veya kısa/dönüşlü kavşak kolları tek homografiyle güvenilir kalibre edilemez. Bu özellik otomatik tehlike uyarısı ya da doğrulanmış gerçek mesafe üretmez; uygulamadaki varsayılan kapalıdır ve bu veri kümesinde yanlış alarmları azalttığı henüz gösterilmemiştir.

`traffic_video4.mp4` için yaklaşık iki bölgeli yol dönüşümü, aynı 938 takip karesindeki kalibrasyonsuz 307 iz-çifti adayını 65 bölge-içi adaya indirdi. Bu yalnızca tanılama karşılaştırmasıdır; alan kapsamı değiştiği ve yer-gerçeği etiketleri olmadığı için yanlış alarm azalması veya doğruluk artışı göstermez. NVIDIA RTX 2050 üzerinde yeniden üretmek için `data/evaluation/traffic_video4_calibrated_risk_diagnostic.md` içindeki komutu izleyin. Bölgelerin elle seçilmiş koordinatları ve yaklaşık (ölçülmemiş) boyutları `data/evaluation/traffic_video4_calibration_zones.json` içinde.

Risk adayları tablosunun altındaki seçim kutusundan bir adayı seçerek adaydan yaklaşık 1 saniye önce başlayan 4 saniyelik kutulu klibi izleyebilirsiniz. Ardından “tehlikeli yakınlaşma”, “tehlikeli değil” veya “belirsiz” diye işaretleyip değerlendirme listesini CSV olarak indirebilirsiniz. Etiketler video dosyasının SHA-256 parmak izine göre `data/annotations/` klasörüne kaydedilir ve aynı video yeniden seçildiğinde yüklenir. İz kimlikleri yeniden analizde değişebileceğinden arayüz mevcut adaylarla eşleşmeyen eski etiketler için uyarı verir; eski kayıtlar korunur ama güncel aday metriğine katılmaz. **Risk puanı karar eşiği** ile eşik üstündeki tahminlerin elle etiketlerle karşılaştırmasını yapabilirsiniz; precision/recall/F1 yalnızca en yüksek puanlı 20 aday içinden net etiketlenenleri kapsar. Belirsiz ve incelenmemiş adaylar dışarıda kalır. Bu seçilmiş aday altkümesindeki değerler tüm videonun doğruluğunu veya aday olmayan zamanlardaki kaçırmaları göstermez. Yeterli pozitif ve negatif etiket yoksa metrikler boş görünür.

Bu bilgisayarda PyTorch CUDA 13.0 ile kurulu. Uygulama GPU kullanımını zorunlu tutar ve CUDA erişilemiyorsa CPU'da analiz başlatmaz; analiz düğmeleri devre dışı kalır. Erişimi normal bilgisayar terminalinde şu komutla kontrol edin: `.venv/bin/python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU yok")'`. İlk satır `True` olmalı. Codex'in kısıtlı komut kabuğu GPU aygıtlarını gizleyebildiği için bu kontrolü ve Streamlit'i proje klasöründeki normal terminalden çalıştırın.


İkinci trafik sahnesinde motosiklet takibi için ayrı bir küçük IDF1 pilotu da vardır: [`data/evaluation/traffic_video4_tracking/README.md`](data/evaluation/traffic_video4_tracking/README.md). Sekiz seçilmiş karede yaklaşık elle çizilmiş kutularla IDF1=0,875 ölçüldü; ilk görünmede bir ID değişimi görüldü. Tek motosiklet/tek sahne ve bağımsız kontrol edilmemiş kutular nedeniyle bu sonuç yalnızca ön incelemedir.


İkinci videodaki kısa motosiklet ID kopması için iz birleştirme kutu ölçek sınırı 1,75 olarak güncellendi. Kaydedilmiş tahminlerin çevrimdışı yeniden işlenmesinde 124→128 ID geçişi birleştirildi; sonraki 7 seçilmiş karede IDF1 1,00, sorunlu ilk kare de dahil 8 karede 0,875 kaldı (ilk karede kutu IoU eşiği geçmiyor). Uygulamanın güncel koduyla 938 kare GPU’da yeniden işlendi (16,05 kare/sn) ve motosiklet ID sayısı 6’dan 5’e indi; yeni tahminler [`predictions.json`](data/evaluation/traffic_video4_tracking/predictions.json) içindedir. Bu küçük pilot daha fazla sahnede doğrulanmalı. Ayrıntı: [`data/evaluation/traffic_video4_tracking/README.md`](data/evaluation/traffic_video4_tracking/README.md).

Kullanıcının kendi videosuna özgü mAP ölçmek için örnek-kare etiketleme aracı mevcuttur; etiket ve kare incelemesi tamamlanmadan bu araç ölçüm üretmez. Proje çapındaki trafik-kamera mAP kanıtı ise MIO-TCD sabit holdout değerlendirmesidir.


YOLO26s ve RT-DETR-L aynı 142 görüntülük, beş hedef sınıfa göre seçilmiş COCO val2017 altkümesinde RTX 2050 ile değerlendirildi: mAP@50 sırasıyla **0,721** ve **0,748**; mAP@50:95 ise **0,540** ve **0,563** oldu. Bu kıyas uygulamanın başındaki **YOLO26s ve RT-DETR-L model karşılaştırması** bölümünde sınıf bazlı AP@50 ve diğer ölçülerle görülebilir. Model çıkarım hızı aynı 640px/batch=4 ölçümünde 84,15 ve 17,32 kare/sn'dir; tam web/video hattının hızı değildir. Bu genel COCO altkümesi trafik kamerası doğruluğunu göstermez (`person` de yalnızca yaya değildir). Trafik videosuna özgü eksiksiz yer-gerçeği etiketleri ve risk olaylarında precision/recall/F1 hâlâ eksiktir. Ayrıntı ve yeniden üretme komutları: [değerlendirme notu](data/evaluation/coco_val2017_subset/README.md) ve [rapor](data/evaluation/coco_val2017_subset/model_comparison.json).

İki model tam web analiziyle RTX 2050 üzerinde iki gerçek trafikte videosunda denendi. 8 saniyelik kavşakta YOLO26s 20,79, RT-DETR-L 4,87 kare/sn; 31 saniyelik yoğun kavşakta sırasıyla 16,05 ve 4,62 kare/sn uçtan uca işledi. Seçilmiş motosiklet karelerinde IDF1 değerleri ilk sahnede 1,00 / 0,3077, ikinci sahnede 0,875 / 0,4828 oldu. Örnekler küçük ve tek sınıf/tek kamera kapsamındadır; genellenebilir model başarısı değildir. Tahmin dosyaları ve sınırlar [birinci](data/evaluation/traffic_video3_tracking/README.md) ve [ikinci takip pilotu raporlarında](data/evaluation/traffic_video4_tracking/README.md) açıklanmıştır.

Gerçek çok izli takip için [UA-DETRAC resmî test kümesinin iki farklı sahnesi](data/evaluation/ua_detrac_test/combined/README.md) ölçüldü: 1.490/1.490 ardışık kare, 44 araç izi ve 11.405 otomobil/van+otobüs etiketi. YOLO26s+ByteTrack RTX 2050'de 92,98 kare/sn model takip hızı verdi; birleşik IDF1=0,8016, HOTA=0,6913 çıktı. Uygulamanın gerçek-video takip karşılaştırma panelinde sahne ve sınıf bazlı sonuçlar görünür. Bu test yaya/motosiklet/kamyon içermediği için bu sınıfların başarısını kanıtlamaz. Yeniden üretme betiği büyük görsel arşivini indirmeden yalnız ilgili sekansların karelerini HTTP aralıklarıyla okur.

Yaya takibi için [MOTChallenge MOT17'nin iki sekansı](data/evaluation/mot17_tracking/README.md) 640/1280 px girişte ölçüldü. Bu dört ölçüm uygulamadaki **Yaya, motosiklet ve kamyon: ek takip ölçümleri** panelinde IDF1/HOTA, kimlik eşleşmesindeki IDFP/IDFN kutu sayıları ve model takip hızıyla görünür. KITTI’nin iki tam sekansında 717 kare, 4 kamyon izi ve 178 kamyon kutusu da iki modelle GPU’da ölçüldü; [kamyon takip raporu](data/evaluation/kitti_tracking/README.md) ve dört karşılaştırma satırı aynı paneldedir. RT-DETR iki sekansta daha yüksek IDF1/HOTA verse de skorlar düşük kaldı. Hareketli kamera ve yalnız dört iz nedeniyle geniş trafik kamerası doğruluğu iddia edilmiyor. 1280 px yaya IDF1/HOTA'yı yükseltirken yanlış izleri artırdığı ve hızı düşürdüğü için uygulamadaki **Küçük/uzak yayalar için yüksek çözünürlüklü ek geçiş** seçeneği varsayılan kapalıdır. Bu ölçüm yaya sınıfına aittir; motosiklet/kamyon veya son kullanıcı kamerası başarısı sayılmaz.

Trafik kamerasına özgü sınıf metrikleri için MIO-TCD Localization'ın 110.000 resmî etiketli eğitim görüntüsünden sabit, görüntü bazında ayrık 22.000 holdout değerlendirdim. RTX 2050 / FP16 / 640 px üzerinde beş sınıf mAP@50 YOLO26s **0,333**, RT-DETR-L **0,493** çıktı. Aynı holdout’ta YOLO26s 1280 px girişle mAP@50 **0,134** verdi; yaya F1 0,296→0,190, motosiklet F1 0,193→0,045 düştü. Bu yüzden uygulamanın giriş boyutu 640 px’e alındı. Bu, model çıkarım hızıdır; tam web video akışı FPS'si değildir. Motosiklet F1'leri 0,193 ve 0,274, yaya F1'leri 0,295 ve 0,213 oldu; küçük sınıflar zayıf kaldı. Ayrıntı ve sınırlar [MIO-TCD sonuçlarında](data/evaluation/mio_tcd_subset/RESULTS.md) ve uygulamadaki **MIO-TCD trafik kamerası karşılaştırması** panelinde gösterilir. Resmî test bölümü kullanılmadı; holdout kamera bazında ayrıştırılamadığı için bağımsız yeni kamera genellemesi sayılmaz.


Motosiklet takibi, [VisDrone doğrulama raporunda](data/evaluation/visdrone_tracking/README.md) iki tam kavşak sekansının 417 karesi/33 kimliği/4.036 kutusu üzerinde ölçüldü. Motor=10 sınıfının kimlik etiketleriyle projeye ait IDF1/HOTA hesaplandı; resmî VisDrone MOT sıralaması değildir. YOLO26s 640 px IDF1 değerleri 0,200/0,000, RT-DETR-L 0,211/0,162 oldu. YOLO 1280 px kıyası 0,186/0,000 verdi; çözünürlük artışı iyileştirmedi. Altı ölçüm uygulamadaki ek takip panelindedir. Sonuçlar, özellikle küçük ve tepeden görülen motosikletlerde temel modellerin zayıf kaldığını gösterir; uygulamanın sürücü birleştirme filtresi bu tanılamada ölçülmez.


[YOLO26s trafik uyarlama deneyi](data/evaluation/mio_tcd_finetune/README.md) tamamlandı: 4.000 eğitim/1.000 iç doğrulama ve 22.000 görüntülük sabit test. MIO test mAP@50 0,333→0,777, motosiklet AP@50 0,126→0,749 arttı. Ancak farklı kaynakların 2.784 karelik takip karşılaştırmasında beş sekans geriledi, bir sekans sıfır kaldı. Bu nedenle aday genel video analizi için kabul edilmedi ve varsayılan değişmedi. Kazanım ve gerilemeler uygulamada ayrı tespit/takip tablolarıyla gösterilir; yüksek tek-veri puanı genel kamera başarısı olarak sunulmaz.


Kalibre risk hesabında göreli hız metre/sn cinsindeyken eski piksel/sn gürültü eşiğinin kullanılması düzeltildi; yavaş yaklaşmaların otomatik elenmesi giderildi. Birim/negatif örnek kontrolleri gerçek olay doğruluğu değildir. Takip JSON'u ve birleşik analiz raporunun `analiz.risk_koordinat_ve_kalibrasyon` alanı, gerçekten kullanılan koordinat sistemini, dönüşüm matrislerini ve birimleri saklar. Saha ölçüsü bulunmadığında `field_measurement_verified: false` kalır. 30 karelik gerçek-video GPU/MP4/JSON akış kontrolü [kanıt dosyasındadır](data/evaluation/calibrated_report_pipeline_check.json); ölçüler yalnız bu yazılım kontrolü için girilmiştir.


Uygulama filtrelerinin etkisi, aynı kayıtlı tahminlerde iki tam yaya sahnesi ve iki dar motosiklet pilotunda ayrıca ölçüldü. Sonuçlar “Yaya, motosiklet ve kamyon: ek takip ölçümleri” panelindeki önce/sonra tablosundadır. Kazanım sınırlı, yanlış eşleşme artışı da vardır; [yöntem ve sınırlamalar](data/evaluation/app_filter_audit/README.md) ayrı kaydedildi.


Kısa yolcu izinin aynı motosiklete ikinci kimlik verdiği boşluk geçişi ayrıca düzeltildi. Aynı tahminlerdeki dokuz yaklaşık motosiklet karesinde IDF1 0,8421→1,0000, HOTA 0,6173→0,7465; bu tam video doğruluğu değildir. Gerçek GPU MP4 çıktısı ve gözlem kanıtı `data/evaluation/motorcycle_gap_output/`, tekrar betiği `scripts/verify_motorcycle_gap_merge.py --render` altındadır. Takip JSON’unda tahminle doldurulmuş kutular ve bu birleştirme ayrı bayraklarla kaydedilir. Önceki [filtre audit kaydı](data/evaluation/app_filter_audit/README.md) yaya düzeltmesinin tarihsel ölçümüdür; [son motosiklet kontrolü](data/evaluation/motorcycle_gap_merge_check.json) ayrı tutulur.


Bağımsız risk etiketleme/ölçüm akışı artık üç türü kapsar: yakınlaşma iki nesne, ani durma ve ters yön bir nesneyle etiketlenir. Hangi türlerin incelendiği açıkça seçilir; eski yakınlaşma kayıtları yeni türler için olaysız referans sayılmaz. Tür bazında ve genel precision/recall/F1 aynı kimlik/zaman eşleşmesiyle hesaplanır. Yakınlaşma puanı eşiği diğer iki kural kararına uygulanmaz. Ayrıntılar [risk ölçüm protokolünde](data/evaluation/PAIR_RISK_PROTOCOL.md). Gerçek bağımsız etiketler henüz mevcut değildir; yazılım kontrolleri gerçek risk doğruluğu olarak sunulmaz.


Bağımsız risk etiketleri başka bilgisayarda hazırlanmışsa aynı videoyu seçip **Tüm videodan bağımsız risk olayı etiketle → Dışarıda hazırlanmış bağımsız etiketleri yükle (JSON)** alanından alabilirsiniz. Dosyanın doğru videoya ait olduğu, süreleri ve yapısı kontrol edilir; taslaklar kendiliğinden tamamlanmış sayılmaz. Değiştirilen kaydın önceki sürümü korunur. Bu bölüm için GPU gerekmez. [İçe aktarma adımları](data/evaluation/PAIR_RISK_PROTOCOL.md) protokolde açıklanır.
# Son eklenen bağımsız ölçümler

25 Aralık: genel planlama tahmini yaklaşık **%97**. Bu, model doğruluğu değildir.
İnsan etiketli CADP'nin 221 karesinde uygulama IDF1/HOTA=0,7232/0,6468 ölçüldü.
Yayımlanmış yol ölçülerine sahip UTFPR kamerasında 9 sensör referansının 8'iyle
eşleşildi; eşleşen araçlarda ortalama mutlak hız hatası 1,14 km/sa.
Kapsam ve yeniden üretme adımları [bağımsız kaynak raporunda](data/evaluation/public_references/README.md).

UTFPR kayıt dosyasını **Video kaynağı → Bilgisayarımdan yükle** üzerinden
açtığınızda bu videoya ait kalibrasyon hazır yüklenir. CADP ve UTFPR sonuçları
bağımsız kaynak raporunda bulunur. Bu ölçüler yalnız kaynak kameraya aittir.
Üç risk türünün bağımsız doğrulaması henüz tamamlanmamıştır.

## OTA risk raporlarını yeniden hesaplama

Kod değiştikten sonra karşılaştırma tablolarını kayıtlı OTA izlerinden tek
komutla doğru sırada yenilemek için proje klasöründe şunu çalıştırın:

```bash
.venv/bin/python scripts/refresh_ota_risk_reports.py
```

Komut mevcut sanal ortamı kullanır; paket kurmaz, GPU'da model çalıştırmaz ve
ham videoları değiştirmez. Sonunda 33 pencerelik varsayılan ölçüm, ayrı 27
pencerelik kamera referansı ölçümü ve kaynak SHA256 kontrolünü yazar. Bunlar
kısmi etiketli tanılamalardır; kullanıcı videosunun risk doğruluğu değildir.

## Düşük kare hızı ve ROCO çatışma pilotu

Video 4 kare/sn altında olduğunda uygulama ve indirilen JSON kısa riskli
yakınlaşmaların kaçabileceğini bildirir. Üç gözleme dayanan süreklilik kontrolü
2,5 FPS'te de çalışabilir duruma getirildi; sürekli yaklaşma ve güvenli ayrım
yazılım senaryolarında doğrulandı.

Resmî ROCO yörüngeleriyle yapılan ilk gerçek kaynak pilotunda 89 görünür
etiketli araç çiftinden hiçbiri olay zamanında doğrulanmış yakınlaşma alarmı
üretmedi. Bu, daha fazla çalışma gerektiğini gösterir; seçilmiş pozitif olaylar
ve varsayılan araç eniyle hesaplanan sonuç web uygulamasının bağımsız P/R/F1'i
değildir. [Yöntem ve sınırlar](ROCO_YAKINLASMA_INCELEMESI.md) ayrı kaydedildi.
