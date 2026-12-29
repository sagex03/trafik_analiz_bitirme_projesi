# Bağımsız kamu referansları — 25 Aralık 2026

Bu çalışma gerçek insan etiketlerini ve yayımlanmış yol ölçülerini projeye ekler.
Eski kullanıcı videolarına etiket veya fiziksel ölçek atamaz.

## CADP: görüntü, nesne kimliği ve çarpışma etiketi

- Kaynak: [yazarların veri sayfası](https://ankitshah009.github.io/accident-forecasting-traffic-camera/),
  [resmî VATIC etiketi](https://github.com/ankitshah009/CarCrash_forecasting_and_detection/blob/master/data/1407.txt),
  [eşleşen 001407 görüntü klasörü](https://drive.google.com/drive/folders/16vpAatZkuLguVMT4n4SMtrf3zu9VR3uE).
- Araştırma/akademik, ticari olmayan kullanım; Shah, Lamare, Nguyen-Anh ve Hauptmann,
  CADP, AVSS 2018, DOI: 10.1109/AVSS.2018.8639160. Görüntüler kaynak yayının
  filigranını içerir; genel ticari yeniden dağıtım izni varsayılmadı.
- 0–220 sıralı, 1280×720 **221 kare**; görünür **20 iz / 3.549 kutu**.
  Otomobil, otobüs ve yaya. Resmî `lost=1` kutular dışlandı;
  `occluded` ve VATIC `generated`/interpolasyon bilgileri korundu.
  `FarRegion` içindeki alan payı ≥%50 olan tahminler değerlendirmeden çıkarıldı.
- RTX2050/YOLO26s/640 px/ByteTrack, aynı kayıt üstünde ham→uygulama:
  **IDF1 0,6872→0,7232; HOTA 0,6371→0,6468**.
  Uygulama sınıf IDF1: otomobil 0,7385; otobüs 1,0000; yaya 0,6641.
  Tek kamera/sahne; motosiklet/kamyon kapsamı yok. Bu sonuçlar son kullanıcı
  kamerasının beş sınıflı nihai kabulü değildir.
- Kaynak ID 0/2, **96–130 dahil karelerde `Colliding`**. Görüntüde otobüs ve
  beyaz otomobilin teması ayrıca incelendi. Bu fiziksel çarpışma etiketi,
  tehlikeli/normal bütün yakınlaşmalar veya ani durma/ters yön anotasyonu değildir.
- Özgün FPS doğrulanamadı. Üretilen sessiz inceleme MP4'ünün 25 FPS'i yalnız
  oynatım tercihidir. Bu dosyanın FPS'ini özgün kayıt hızı diye kullanmayın.
  Kimlik ölçümü kare temellidir; FPS'e ihtiyaç duymaz. Risk tarafında 20/25/30 FPS
  açık duyarlılık denemesi yapıldı. Gerçek iz eşlemesi 0→1, 2→57; bu çiftteki
  en yüksek aday puanı sırasıyla 38/41/42. **60 eşiğinde çarpışan çift uyarılmıyor.**
  Buradan risk precision/recall/F1 veya doğrulanmış saniye hesabı çıkarılmadı.
- Kanıtlar: `cadp_ground_truth.json`, `cadp_collision_reference.json`,
  `cadp_raw_metrics.json`, `cadp_app_metrics.json`, `cadp_summary.json`.
  Karelerin tek tek kaynak ID/SHA256 kaydı üst klasörde `cadp_1407_sources.json`.
  Model ve uygulama sürüm hash'leri `cadp_capture.json` içinde.

## UTFPR: yayımlanmış yol ölçüleri ve bağımsız hız sensörü

- Kaynak: [yazarların veri sayfası](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/),
  [birincil makale](https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/Paper_ITS_final.pdf),
  [resmî kod ve şerit çizimi](https://github.com/dluvizon/vehicle-dsm).
  Luvizon, Nassu, Minetto, *A Video-Based System for Vehicle Speed Measurement
  in Urban Roadways*, IEEE TITS, DOI: 10.1109/TITS.2016.2606369.
  Veri araştırma amaçlı yayımlanmıştır; kodun MIT lisansı video üzerinde sınırsız
  ticari hak varmış gibi yorumlanmadı.
- Makale bölüm VI: asfalt üzerindeki ölçüm alanı **4,8 m × 2,0 m**.
  Her şeridin dört köşesi yazarların `example-lanes.png` çiziminden yaklaşık
  1–3 piksel duyarlılıkla sayısallaştırıldı. Dönüşüm bu ölçülerle yeniden kuruldu;
  `lanes.xml` içindeki farklı ölçüm ROI'si fiziksel dikdörtgen gibi kullanılmadı.
- Makale VII-A: gerçek kayıt hızı **30,15 FPS**. Ham `.h264` dosyasının otomatik
  zaman bilgisi hatalı/varsayılan olduğundan kullanılmadı. Resmî 547.659.776
  baytlık videonun yalnız ilk **32.000.000 baytı** HTTP Range ile alındı.
  Bozuk kesilmiş son karelere gelmeden ilk **360 kare / 11,94 sn** sessiz MP4
  üretildi. 7 GB'lık bütün veri veya ses indirilmedi.
- XML'deki insan işaretli plaka ilk-görünüm kutusu ve indüktif döngü hız referansı
  birlikte kullanıldı. Tam 360-kare aralığına sığan bütün 9 uygun kayıt alındı;
  8'i ≥%80 plaka kapsaması ve tekil tahmin şartıyla eşleşti, 1'i eşleşmedi.
  Hız: uygulama araç kutusu alt-orta noktası, şeridin homografisi, GT penceresinde
  doğrusal hareket kestirimi. Sensör değerine göre ölçek/eşik/parametre uydurulmadı.
- **Eşleşme 8/9; MAE 1,1403 km/sa; bias −0,7463 km/sa.** Eşleşen 8 aracın
  tamamında hata [−3,+2] km/sa aralığında; eşleşmeyen araç MAE'ye dahil değildir.
  Bu küçük bir tanılama; sertifikalı hız ölçer veya geniş kabul iddiası değildir.
  Bazı araç kutuları görüntüde gereğinden geniş; kutu tabanlı risk mesafesi için
  bu hata ayrıca önemlidir. İyi hız pilotu tüm kutuların doğru olduğu anlamına gelmez.
- Her şeridin koordinatı bağımsızdır. Şeritler arası mesafe/ofset ölçülmedi;
  bu dönüşümleri ortak dünya koordinatı gibi birleştirmeyin.
  Web'de yalnız **tam video SHA256 eşleşmesinde** hazır kalibrasyon açılır.
  Farklı video seçilince kaldırılır. Risk yalnız aynı renkli ölçüm bölgesindeki
  çiftlere uygulanır; hız denemesi ise XML gözlem penceresindeki yörüngeyi kullanır.
- `source_dimensions_measured=true`: kaynağın yayımlanmış ölçüsü.
  `field_measurement_verified=false`: uygulama için ayrıca tam saha doğrulaması
  yapılmış değildir. Eski kullanıcı kameralarının fiziksel boyutları hâlâ bilinmiyor.
- Kanıtlar: `utfpr_sources.json`, `utfpr_calibration.json`,
  `utfpr_capture.json`, `utfpr_speed_check.json`, `ui_check.json`.

## Mevcut ortamda yeniden üretme

Kurulum gerekmez; mevcut sanal ortamı kullanın. İndirme betikleri doğrulanmış
yerel dosyaları korur. GPU çıkarımı mevcut capture dosyası varsa **tekrarlanmaz**.

```bash
.venv/bin/python scripts/download_cadp_1407.py
.venv/bin/python scripts/prepare_utfpr_reference.py
.venv/bin/python scripts/evaluate_public_references.py
.venv/bin/python scripts/verify_public_reference_ui.py
```

Üçüncü komut ilk çalıştırmada CUDA gerektirir, CPU'ya geçmez. Capture içindeki
özgün uygulama/model hash'leri korunur; yalnız arayüz değişince tekrar GPU analizi
gerekmez. UI kontrolü gerçek Streamlit bileşeninde ölçülü örnek seçimini, hazır
geometriyi, yanlış kamera reddini ve kaynak değişiminde kaldırmayı sınar.

## Kalan doğrulama

CADP çarpışması, üç risk tanımının tamamını kapsayan negatif/pozitif referans
yerine konamaz. Doğrulanmış zaman tabanı ve uygun risk türü kapsamı gerekir.
Kullanıcı videolarında tam temsil edici nesne/takip etiketleri ve özellikle
motosiklet/kamyon genellemesi de henüz tamamlanmadı. Bu yüzden kabul %100 değil;
mevcut genel planlama tahmini %97'dir.
