# Trafik analiz projesi — kısa devir özeti

Güncelleme: 25 Aralık 2026. Amaç ve kapsam değişmedi: gereksinimlerdeki web uygulamasını ve başarı ölçütlerini tamamla; yalnız tüm kabul maddeleri doğrulanınca %100 de. Kullanıcı bilgisayar konusunda adım adım anlatım istiyor. Tokenları ekonomik kullan, doğrudan kabul maddelerine odaklan, gereksiz deney açma.

## Yetkili durum kaynakları

- Güncel kabul durumu: `KABUL_KONTROL_LISTESI.md`.
- Tam geçmiş: `PROJE_GUNLUGU.md`; tamamını her tur tekrar okuma, gerektiğinde son kayıtları oku.
- Uygulama: `app.py` (Streamlit). Ortam zaten `.venv`; paket kurmadan önce kontrol et.
- İlerleme yaklaşık %96 planlama tahmini; doğruluk veya kabul başarı oranı değildir. %100 kanıtlanmadı.

## Hazır olanlar

GPU zorunlu video analizi, beş sınıf, ByteTrack, sürücü/yolcu eşleme filtreleri, sayım/yön/yoğunluk, gerçek başlangıç saatiyle saatlik gruplama, ani durma/ters yön/yakınlaşma adayları, JSON raporları ve model karşılaştırması. Tüm yakınlaşma bölümleri kayıtlı; yalnız ilk 20 çifte bağlı saatlik grafik sınırı giderildi.

Risk referans etiketlerini tüm videodan girme, kalıcı kaydetme, referans-ID eşleme ve çift/zaman precision/recall/F1 arayüzü var. Taslak etiketler ölçüme alınmaz. Modelin hiç üretmediği olay FN, eşleşmeyen/yinelenen alarmlar FP sayılır. Protokol: `data/evaluation/PAIR_RISK_PROTOCOL.md`.

## Ölçüm kanıtı ve model kararı

- Sabit 22.000 MIO görüntüsü: temel YOLO26s mAP@50=0,3327, RT-DETR-L=0,4934.
- 4.000 eğitim/1.000 iç doğrulamayla 8 epoch GPU eğitimi tamamlandı. 503 yinelenen aday içerik elendi; eğitim/iç doğrulama/test arasında birebir içerik çakışması yok. Kamera grupları bilinmiyor.
- Uyarlanmış YOLO MIO testinde mAP@50=0,7773; motosiklet AP@50=0,7486. Ancak farklı kaynakların 2.784 takip karesinde beş sekans geriledi, birinde sıfır kaldı. Genel model olarak kabul edilmedi. Varsayılan hâlâ temel YOLO26s; aday seçilebilir analiz modeli yapılmadı.
- Deney raporu: `data/evaluation/mio_tcd_finetune/README.md`. Makine kararı: `adapted_tracking_comparison.json`.
- UA-DETRAC iki sahne/1.490 kare/44 araç izi; MOT17 iki sahne/1.650 kare/145 yaya izi; KITTI iki sahne/717 kare/4 kamyon izi; VisDrone iki sahne/417 kare/33 motosiklet izi ölçüldü. Kapsam/sınırlamalar ilgili veri dizini README dosyalarında. Bazı sınıflar/kameralarda başarım düşük.
- Önceki eğitim ve veri aktarım oturumları terminal duruma ulaştı; geçmiş günlük veya PID dosyası canlı işlem kanıtı sayılmaz. Yeniden çalıştırmadan önce araçla mevcut durumu kontrol et.

## En son düzeltme ve sıradaki somut iş

`estimate_approach_risks` içinde piksel/s için kullanılan göreli hız karesinin 1 eşiği metre/s hesabına da uygulanıyordu. Kalibre yol düzleminde yalnız sıfıra yakın hareket için 1e-8 kullanıldı; kalibrasyonsuz eski eşik korundu.

`data/evaluation/calibrated_risk_unit_checks.json`: doğrusal ve sabit-dönüş kiplerinde 0,5 m/sn yaklaşma artık bulunuyor; duran, eş hızla paralel, uzaklaşan ve yanal ayrık örnekler alarm üretmiyor. 938 gerçek-video karesinin kalibrasyonsuz sonucu eski işlevle birebir aynı (307 çift). Bunlar işlev kontrolleridir, gerçek risk P/R/F1 değildir.

Takip JSON'una ve birleşik rapora `risk_coordinate_configuration` / `risk_koordinat_ve_kalibrasyon` eklendi: kullanılan birimler, dönüşüm bölgeleri ve saha doğrulamasının yapılmadığı kaydedilir. Derleme kontrolü geçti. **GPU/rapor kontrolü tamamlandı:** 30 gerçek video karesi RTX 2050'de işlendi; giriş/tahmin/MP4 30/30/30 eşleşti, kalibrasyon rapora kayıpsız geçti ve saha doğrulaması false kaldı. Kanıt `data/evaluation/calibrated_report_pipeline_check.json`, tekrar komutu `scripts/verify_calibrated_report_pipeline.py`. `load_app_helpers` doğrudan scripts/ komutlarında proje kökü importlarını bulacak şekilde düzeltildi. Sıradaki işleri güncel kabul listesindeki açık maddelerden seç; gereksiz yeni veri/model denemesi açma.

## Son tamamlanan parça: saatlik üç tür risk grafiği

Yakınlaşma, ani durma ve ters yön saatlik özette ayrı sütun/renklerle sayılır; yakınlaşma boşken de grafik gösterilir. Kayıt tarihi/saati artık her yoğunluk aralığında girilebilir; risk saati gerçek saate hizalanırken kısa yoğunluk aralığı video süresinde kalır. Birleşik raporda analizdeki kayıt başlangıcı risk_zaman_tabanı alanındadır. scripts/verify_hourly_risk_summary.py ve data/evaluation/hourly_risk_summary_check.json: gece yarısı/saat sınırı, 3 tür, yakınlaşmasız grafik, 10 sn yoğunlukta saat girişi, JSON aktarımı geçti. Sentetik işlev kanıtı; risk doğruluğu değildir.

## Son parça: gerçek takipte uygulama filtrelerinin ölçümü

Ortak postprocess_video_detections işlevi uygulama/değerlendirmede aynıdır. scripts/evaluate_app_filter_tracking.py ile 2.839 kare RTX 2050'de güven puanlarıyla yakalandı (MOT17 600+1.050, kullanıcı videoları 251+938); bütün işler terminal. Mevcut capture JSON varsa yeniden inference reddedilir. Yaya küçüldüğünde tüm aynı izdeki güven kanıtını koruyan düzeltme: MOT17-02 IDF1/HOTA 0,2545/0,2498→0,2611/0,2528, 86 ek doğru kare eşleşmesi; MOT17-04 0,3440/0,3144→0,3439/0,3144. Toplam 21 ek IDFP; evrensel iyileşme değil. Moto süre uzatımını kısaltma denemesi gerçek scooter eşleşmesini bozduğundan geri alındı. Son sürümde iki kullanıcı motosiklet pilotu aynı tahminde eski/yeni birebir aynı; sadece 17 yaklaşık etiketli kare. Önceki farklı çalıştırma skorlarıyla kıyas yapma. Eski iki işlevin snapshot tam-kaynak SHA'sı doğrulandı. UI dört önce/sonra satırı ve sınırlamaları gösterir; AppTest/derleme/diff geçti. Ayrıntı data/evaluation/app_filter_audit/README.md, comparison.json. Filtreli yaya sonucu ham takipten düşük; ana kabul engelleri kapanmadı.

## Kullanıcıdan eksik bilgi

- Kullanıcı 25 Aralık'ta gerçek yol mesafesini bilmediğini söyledi. Ölçülmüş saha mesafesi yok; tahminî genişlik/uzunluk fiziksel doğrulama gibi sunulamaz. Piksel analizi kullanılabilir.
- Bağımsız insan risk etiketlerini kimin kontrol edebileceği daha önce soruldu; yanıt henüz yok. Mevcut `data/annotations` içindeki eski risk kayıtları iki belirsiz aday içeriyor; bağımsız tam referans veri değildir.
- Bu eksikleri uydurma veri veya sentetik kontrol puanıyla kapatma. Kullanıcıdan aynı soruyu gereksiz tekrar isteme.

## Ekonomik çalışma düzeni

Küçük, somut kabul paketleriyle ilerle. Aynı geçmişi/raporu tekrar tekrar okuma; araç çıktısını sınırlı tut. Uzun işlemi tek oturumda takip et, sırf gözlem süresi doldu diye yeniden başlatma. Aynı başarılı kontrolü değişiklik veya yeni hata yokken tekrarlama. Her yeni eğitim/indirme için hangi açık kabul maddesini kapatacağını önceden belirt. Tamamlanan parçayı günlüğe kısa yaz.

## Son web kontrolü

25 Aralık: Gerçek IAB tarayıcıda kısa örnek analizi 251 kare/RTX2050/38,90 FPS ile tamamlandı. Birleşik JSON indirme ve ekran tutarlılığı geçti; 36+1+2=39 saatlik aday. data/evaluation/browser_acceptance/check.json ve traffic_video3_report.json. Upload dosya seçici otomasyonu zaman aşımıyla koptu; upload doğrulandı denmedi. Streamlit GPU erişimli sunucusu 127.0.0.1:8501 açık, exec session89087; canlılık gerektiğinde aynı handle/işlemden kontrol edilmeli, körlemesine yeniden başlatılmamalı. Sonuç sekmesi açık bırakıldı.

## Son düzeltme: tek motosiklette iki ID ve sahte risk çifti

25 Aralık: Kaynak ve son MP4 Video Understanding ile 7,9–8,23 sn aralığında incelendi. Önceki tarayıcı sonucundaki #21/#48 aynı motosiklet/sürücü-yolcuya aitti. merge_motorcycle_gap_fragments, uzun izin tahminî boşluğundaki kısa yolcu izini gerçek ortak örtüşme kanıtıyla birleştirir; birden fazla adayda vazgeçer, taşıt boyutunu gerçek anchor ile korur. İlk daha dar yolcu-kutusu sürümü görsel incelemede yetersizdi, son geometri düzeltildi.

Aynı 9 etiketli karede IDF1 0,8421→1,0000, HOTA 0,6173→0,7465; ikinci kullanıcı motosiklet pilotu aynı kaldı. 4 yakalama/2.839 karede diğer sınıflar aynı. Sahte moto-moto risk çifti kalktı. Son GPU render 251/251/251 kare, tek ID21, 46,43 FPS. Son video data/evaluation/motorcycle_gap_output/corrected_traffic_video3.mp4 (Git dışında), kanıt motorcycle_gap_merge_check.json, tekrar scripts/verify_motorcycle_gap_merge.py --render. Tüm kontrol oturumları terminal. JSON interpolated/rider_merged/gap_fragment_merged ve processing_version=gap-fragments-v1 içerir; analiz imzası eski oturum sonucunu temizler. UI güncel 1,0/0,7465 satırı AppTest ile geçti. app_filter_audit/comparison.json önceki yaya düzeltmesinin tarihsel kaydıdır; yeni motosiklet kanıtı ayrı dosyadadır. Bağımsız insan etiketleri/saha ölçüleri hâlâ yok; boşlukta konum hataları tamamen kapanmadı.

## En son: üç türde bağımsız risk ölçümü

25 Aralık kabul denetiminde ölçümün yalnız yakınlaşmayı kapsadığı bulundu. UI/JSON/CLI artık approach (2 ID), sudden_stop/wrong_way (1 ID) için tür/kimlik/zaman eşleştirir; genel mikro + per_event_type P/R/F1 verir. reviewed_event_types kapsamı zorunlu; eski türsüz etiketler yalnız approach sayılır. Yeni türlerde eski analizde event_candidates yoksa yeniden analiz istenir. Yakınlaşma puanı eşiği diğer iki türün kural kararına uygulanmaz. Stop/ters yön kanıt aralıkları tahminlerin fiziksel tehlike süresi değildir. Yeni canonical rapor alanı bagimsiz_olay_turu_risk_precision_recall_f1; eski çift alanı yalnız yaklaşmada dolu. İşleme sürümü PROCESSING_VERSION=gap-fragments-v1-typed-risk-v1. verify_motorcycle_gap_merge GPU kontrolü sürüm sabitini okur ve tüm türlerin aktarımını kontrol eder.

verify_typed_risk_evaluation.py UI/CLI/rapor ve yanlış tür/FP/FN/kimlik/legacy kontrollerini yapar; typed_risk_evaluation_check.json sentetik yazılım kanıtı, gerçek risk puanı değildir. GPU gerçek 251 karede 34 yaklaşma+1 stop+2 ters=37 aday, tek motoID21, 46,71 FPS. Son GPU/metric/CLI/UI süreçleri terminal. Protokol güncellendi; gerçek bağımsız insan etiketleri ve ölçülmüş yol mesafesi hâlâ yok. %100 kabul kanıtlanmadı.

## Son durum: yükleme/kaldırma ve kabul için dış kanıtlar

Gerçek Streamlit UploadedFile GPU akışı verify_upload_workflow.py ile geçti: 251 kare/RTX2050/45,32 FPS/37 aday. Dosya kaldırmada eski sonuç→NameError fiilen bulundu; clear_analysis_results ortak işleviyle kaynak değişimi/kaldırma temizlendi, bozuk videoda analiz kapandı. Kontrol upload_acceptance/check.json. Yerel OS dosya seçicisi yerine gerçek Streamlit bileşeni sınandı; tarayıcı indirmesi önceki browser_acceptance kaydında. Bütün test oturumları terminal.

acceptance_audit.json özgün 6 gereksinim+web çıktısının kanıtlarını eşler; objective_complete=false. Bağımsız risk reference dosyası 0; user-camera annotation_review human_reviewed/labels_complete=false; saha ölçümü verified=false. Bu aynı dış koşullar son üç hedef turunda sürüyor. Yeni gerçek veri olmadan test/kurulum/eğitim tekrarıyla %100 ilan etme. Kalan kabul için bağımsız tam-aralık risk etiketleri, temsil edici kamera tespit/takip anotasyonu ve ölçülmüş yol geometrisi gerekiyor.

## Son yeniden etkinleştirme: referans JSON içe aktarma

Kullanıcı blocked hedefini active yaptı; bu, yeni dış veri veya kabul kapsamı değişikliği değildir. Yeni dönem ilk turunda mevcut pair_reference dosyaları hâlâ 0. Bağımsız inceleyici sağlayıp sağlayamayacağı async soruldu; cevap henüz yok.

pair_annotations.validate_reference_review ve web JSON içe alma eklendi. Video SHA/süre, schema1/2, reference ID uzayı, tip/nesne sayısı, booleans, finite zamanlar ve yinelenen olaylar doğrulanır. Okuma/yazma da doğrular. Önceki baytlar data/annotations/history altında içerik adresli korunur; benzersiz atomik temp dosyası kullanılır. Taslaklar tam inceleme olmaz; eski veriler yalnız yaklaşmayı kapsar. İçe aktarınca eski tamamlandı checkbox durumları temizlenir. Etiketleme GPU gerektirmez, analiz gerektirir.

verify_reference_import.py geçici klasörde 11 geçersiz biçim, tarih/süre/video, taslak/legacy ve UI import/değişim/hata/yedekleme kontrollerini geçti. reference_import_check.json yazılım kanıtı, gerçek etiket değil. Gerçek data/annotations içinde yeni pair_reference yok. İnsan/saha gereksinimleri aynı, %100 kabul yok. Yeniden etkinleştirme sonrası blocked denetimi yeni dönemdir; önceki dönemin tekrar sayısını taşıma.

## Dış veri bekleyen son durum

Yeniden etkinleştirme sonrası referans içe aktarma bitti; izleyen kontrollerde gerçek etiket/ölçü gelmedi. pair_reference ve Downloads/risk_referans_etiketleri dosyaları 0; kamera incelemesi false/false; ölçüm verified=false. Bağımsız inceleyici async sorusu yanıtsız. Hedef yeniden blocked olarak güncellenir; uygulama tamamlandı sayılmaz. Yeni gerçek veri veya inceleyici yanıtı gelirse doğrulayıp özgün kabul kapsamıyla devam et.


## Son somut ilerleme: kamu etiketleri ve ölçülü kamera bulundu

Kullanıcının “eksik etiketleri/yol ölçülerini sen bul” isteğiyle CADP ve UTFPR resmî verileri indirildi; artık yalnız dış veri beklemeye dönmeyin. Ayrıntılar data/evaluation/public_references/README.md. Brno eskihost erişimsiz; estimated homography ZIP'leri GT değil, onlarla oyalanma.

CADP raw/cadp/001407 221JPEG+1407.txt; publicDrive folder16vpAatZkuLguVMT4n4SMtrf3zu9VR3uE, 20görünüriz3549kutu, car/bus/person. download_cadp_1407.py kaldığı yerden sürer, cadp_1407_sources.json herJPEGhash/DriveID. sourceFPS BİLİNMİYOR. frame_review_assumed25fps.mp4 ve cadp_annotated.mp4 yalnız inceleme25FPS. Lost dışlanır, FarRegion>=50% maskelenir, occluded/interpolated resmîGT korunur. evaluate_public_references.py gerçekGPUcapture'ı bir kez aldı, cachevarsa tekrar inferenceYOK. CADP ham/app IDF1 .6872/.7232,HOTA .6371/.6468. Capture appsha231aff71c780... UI değişikliklerinden öncedir; nümerikfiltreler değişmedi, orijinalsha korunur.

Colliding GT0/2,frames96..130; app1/57globalIoUeşlemesi. Fiziksel çarpışma≠tümnear-missGT.20/25/30FPS varsayımında apppairpeak38/41/42,60'a ulaşmıyor. OracleGTboxsenaryosu da40/43/45. cadp_summary risk FPSsensitivity tanılaması, bağımsıznihairiskP/R/F1değil. Hiçpair_reference dosyası oluşturulmadı; eksikscope/timing sahteleştirilmedi.

UTFPR raw/utfpr/Set01_video01_prefix.h264 ilk32MB/547659776total, XML+officialexample-lanes.png. prepare_utfpr_reference.py resmîverileri boundedindirir/cacheler; ilk360frame sessiz30.15FPS mp4. PaperVI loop2.0×4.8m;VIIA fps30.15, rawH264ffprobe25varsayımınıkullanma. LOOPS3poligon resmîçizimden1–3pxyaklaşıkdigitize; lanes.xml başkaROI! utfpr_calibration.json üçbağımsızH, birbirineoffsetyok. Sensörrefs9eligible8matched1miss; MAE1.1403bias-.7463kmh,8/8[-3,+2]. NoGTfit. BazıhamYOLOkutularıçokgeniş; buhızpilotu tümriskgeometrisikanıtıdeğil.

App yeni panel/JSON/videolar + “Ölçülü örnek: UTFPR yol kamerası (12 sn)”. load_measured_road_preset yalnızclipSHA2e3de0435ad8a005df029a684a9f750f8c527b30878b41655324b10e7ad7f69a'ya kaynakölçüleriyükler. describe_risk_coordinates yeni source_dimensions_measured trueolabilir amafield_measurement_verifiedfalsekorur; metadataölçükaynağıekli. Manualcalibminlength5→0.5, yayımlanmış4.8engellenmiyor. verify_public_reference_ui.py actualAppTestnormal→UTFPR→normal passed ui_check.json. BütünGPU/indirme/UIexecişleriterminal;sonrender50247terminalolduğunupollsonucuokuyabilirsin. Güncelkabultahmini97, acceptance_audit objective_completefalse. Hedef kullanıcıactiveyaptı, şuandurumactive; yeniilerlemevarblockedtekrarınaeskiturnsayısınıtaşıma. SıradakikonugenişetkiliuygunFPSriskGTvebaşarım; boştest/eğitimtekrarlarıyapma.

Son canlı browser: localhost tab1/browser2, UTFPR sample seçili, yeni kaynak paneli açık ve deliverable. Streamlit önce kapalıydı; GPU erişimli exec session92399 ile yeniden başlatıldı, çalışır bırakıldı. browser_check.json canlı UI kanıtı. Bütün veri/GPU/test/render işleri terminal; yalnız web sunucusu92399 kalıcı çalışıyor.


## Son adım: risk ölçeği düzeltmesi ve OTA tanılaması

Yetkili rapor: data/evaluation/ota_risk/README.md ve comparison.json. İki kamera, 33 pencere, 20.888 kare, 36,5 dk; 8 near19, 7 wrong22/23, 6 braking30 ve 12 normal-kabul bağlam. Raw/ota_risk içinde dondurulmuş pencereler ve 154,14 MB range cache var. Tüm indirme/ölçüm/GPU test işleri terminal; yalnız Streamlit session92399 çalışır bırakıldı. Gereksiz tekrar çıkarımı/eğitim/tam veri indirmesi yapma.

Kritik: /data/raw/ota_risk/source_thesis.pdf bölüm4.1, model-sıralı adayların insan incelemesini anlatıyor; tam video etiketi değil. source.json/comparison.json bunu kaydeder, fully_reviewed=false. Eski baseline/normalized_metrics kaynak alanı tez okunmadan önce yazıldı; güncel source.json/comparison.json yetkilidir. YOLOv8 kutu/kimlikleri model girdisi; bizim uçtan uca metriğimiz değil. Yalnız fail aktörün ID'si var; partner bilinmiyor. Strong braking ≠ complete-stop GT.

app.py: risk_pixel_scale(frame_height=None), 1080p referanslı piksel eşikleri. Gerçek detect_full_video üç risk işlevine height verir; raporda input_frame_height, pixel_threshold_scale ve reference_height var. Metre eşiği1e-8 korunur. HeightNone eski API davranışını korur. PROCESSING_VERSION=gap-fragments-v1-typed-risk-v1-resolution-v1.

verify_risk_resolution.py: kontrollü 5 çözünürlük ve eşleştirici FP/FN kontrolleri geçti. compare_ota_risk_pilot.py: 33 gerçek pencerede olay kimlik/zaman/puan imzaları 180p/1080p aynı; önceki1080p sonuçları korunur. GPU720p251kare45,67FPS, tekmoto21/37aday; GPU1080p30kare kalibrasyon aktarımı da geçti. verify_public_reference_ui.py yeni panel ekliyken passed.

Uygulama eşiği30 + IoU.1: near2TP/470FP/6FN, wrong0/31/7, braking-proxy0/111/6. FP/P/R/F1 kısmi etiket nedeniyle yaklaşık. Yalnız olay kesişmesi tanımı ayrı: near4TP, braking2TP; yanlış tanımları birleştirme. Yerel leave-one-track-out yön denemesi de7olayı kaçırdı, FP31→30. Üretime alınmadı; rejected_local_flow_functions.json ve local_flow_metrics.json saklandı. --local-flow yalnız bu arşivden tekrar üretir. Parametre taramasıyla yetersiz denemeyi varsayılana geçirme.

UI: mevcut public-reference expander içinde OTA uyarısı, yaklaşık tablo ve JSON var; gerçek Streamlit bileşen testi geçti. Yeni OTA kısmı canlı tarayıcıda henüz görülmedi; bunu gördüm diye iddia etme. Goal active, tahmin97, objective_complete=false. Yeni veri ve gerçek hata bulunduğu için eski blocked tekrar sayısını taşıma.

Sıradaki somut iş: kavşakta izin verilen yol yönünü kamera geometrisiyle tanımlamak; iki global görüntü yarısı yeterli değil. Sağlam hareket/mesafe hesabı da risk alarmlarında zayıf. Eksiksiz etiket gerekirse StreetScene CarStopping/wrong-direction kapsamını önce küçük resmî metaveriden incele; büyük indirme/boş test/eğitim döngüsüne girme. OTA'yı tam bağımsız kabul diye içe aktarma, %100 ilan etme.


## Kullanıcı hedefi kaldırdı; 10 dakikalık teslim isteği

Kalıcı goal temizlendi; otomatik çalışmayı sürdürme veya yeniden hedef açma. Kullanıcının yeni isteği mevcut işi 10dk'da teslim etmek. Başlangıç 2026-12-25 09:52:57UTC (12:52:57TR), son sınır10:02:57UTC.

Kamera referansı modülü direction_reference.py web'e isteğe bağlı bağlandı. Profil yokken global yöntem değişmez. Profil sahne ORB/affine eşleşmesiyle kontrol edilir; farklı/kaymış kamera reddedilir. Analiz sonucundan JSON export ve yeni kayıtta import var. Kullanılan profil/mode ana rapora aktarılır; bozuk profil eski sonucu temizler. İşlem sürümü flow-reference-v1 eklendi.

Dondurulmuş normal ilk3pencere/kamera referans, diğer27test: module4TP6FP3FN (F1.4706); aynıtestbaseline0TP21FP7FN. prototypefunction4TP7FP idi, üretimmodülü güncel4/6/3. Partial-label/provider-YOLOv8 proxy sınırı korunur. reference_flow_module_metrics.json ve profileJSON'lar kameragörseli içermeyen benchmark verisi, web'e farklıklip için doğrudan yüklenemez.

verify_direction_reference.py son başarılı kontrol: profil doğrulama, farklı/hareketli kamera reddi, IDreuse, gerçekAppTestimport/remove ve GPU30kare/ana rapor. reference_ui_gpu_check.json. Ayrı export AppTest reference_export_check.json passed. baslat.sh mevcutGPU/ortamı kontrol eder ve çalışan sunucuda ikinci süreç başlatmaz; testpassed. Teslim raporu ve kaynakpaketi hazırlanıyor/tamamlandı. Son artefakt adları TESLIM_RAPORU.md, teslim/trafik_analiz_kaynak_kod.zip. Hedef%100 değil, açıkbilimselkabul reportta.
