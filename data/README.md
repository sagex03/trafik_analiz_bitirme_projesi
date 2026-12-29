# Örnek gerçek trafik videosu

## Yeni örnek: yoğun kavşak

`traffic_video4.mp4`, bilgisayardaki İndirilenler klasöründe bulunan `5681670-hd_1920_1080_30fps.mp4` dosyasından proje klasörüne kopyalanmıştır. Dosya adı Pexels video numarası biçimine benziyor; ancak özgün içerik sayfası ve üretici adı bu çalışma sırasında doğrulanamadı. Bu nedenle videonun lisans/atıf bilgisi doğrulanmış kabul edilmemelidir. Kaynağın telif ve kullanım koşullarını teyit etmeden videoyu projeyi kamuya açık biçimde yayımlarken kullanmayın.

- Dosya özellikleri: H.264, 1920 × 1080, yaklaşık 29.97 FPS, 31.3 saniye, 22.8 MB.
- Kare incelemesinde yoğun, sabit kamera açılı yol/kavşak trafiği görülüyor. Çizgi geçişi ve yön sayımı için önceki kısa örnekten daha elverişli.
- Bu video `data/raw/traffic_video4.mp4` konumunda tutulur ve `.gitignore` nedeniyle Git'e eklenmez.

## Önceki örnek: Zenodo kavşak videosu

Uygulamadaki örnek, Tiago Silva tarafından yayımlanan **Dataset for Traffic Evaluation** kaydındaki `video3.mp4` dosyasıdır.

- Kaynak ve atıf: [Zenodo kaydı](https://zenodo.org/records/14041920)
- Yayınlayan: Tiago Silva, Instituto Politécnico de Lisboa
- Kaydın lisans beyanı: CC BY 4.0 ve MIT
- Dosyanın özellikleri: H.264, 1280 × 720, 30 FPS, yaklaşık 8.4 saniye
- Bu örnekte trafik görüntüsünün üzerinde videonun başlığı ve oynatıcı arayüzünden kalma grafikler görünür. Algılama ve takip denemelerinde bu durum dikkate alınmalıdır.

Video dosyası `.gitignore` ile Git dışında tutulur. Kaydı yeniden indirmek isterseniz Zenodo sayfasından `video3.mp4` dosyasını indirip `data/raw/traffic_video3.mp4` konumuna koyun. Bu örnek araştırma/öğrenme denemesi içindir; lisans ve atıf koşulları için kaynak kaydını kontrol edin.


## Analiz notları (Parça 5)

- Yeni yoğun trafik örneğinde küçük nesneler için YOLO giriş boyutu 960, alt güven eşiği %10 kullanılır. Bu, nesne yakalamayı artırabilir ama daha fazla hatalı kutu da üretebilir.
- Kişilerde minimum kutu yüksekliği 18 piksel veya görüntü yüksekliğinin %1,5'idir.
- Sayım çizgisi yüksekliği ve sol/sağ şerit ayırıcı yüzdesi uygulama ekranından değiştirilebilir. Sayılar takip kalitesiyle sınırlıdır ve referans etiket olmadan ölçüm doğruluğu sayılmaz.

## Ön değerlendirme etiketleri

`evaluation/traffic_video4_sample/` içinde yeni örnek videodan çıkarılan beş kesitin yerel YOLO biçimli etiketleri bulunur. Beş hedef sınıf örneklenmiştir, ancak her sınıf ayrı kapsamlı görüntülerde ölçülür; 10 kutuluk bu küçük pilot genel başarı ölçümü için yeterli değildir. Kaynak videonun lisansı doğrulanana kadar kırpılmış görüntü dosyaları `.gitignore` ile Git dışında tutulur. Sınırlamalar, ölçüm sonucu ve yeniden üretme adımları ilgili klasörün README'sindedir.

Ortak kapsamlı test kümesi için `scripts/sample_evaluation_frames.py` her 3 saniyede bir kare çıkarır ve `evaluation/traffic_video4_common/manifest.json` oluşturur. Bu kareler henüz etiketli değildir; bu nedenle metrik hesaplamasında kullanılmamalıdır. Etiketleme tamamlandığında her karede beş hedef sınıfın tamamı gözden geçirilmelidir.


## Bağımsız kamu referansları (25 Aralık 2026)

`raw/cadp/001407`: yazarların public Drive klasöründen 221 özgün kare ve resmî VATIC 1407.txt; otomobil/otobüs/yaya kimlikleri ve Colliding öznitelikleri. `raw/utfpr`: resmî Set01_video01 H264'ün ilk 32 MB'ı, XML sensör etiketleri, yazarların yol çizimi ve yayımlanmış 2,0×4,8 m alanlara ait kalibrasyon. İlk 360 kare/30,15 FPS sessiz MP4 web'de yeni örnektir. Araştırma lisansı/kapsamı ve kaynak/hash bilgileri `evaluation/public_references/README.md` ve manifestlerde. Veri dosyaları .gitignore kapsamında, kaynak ve ölçüm raporları korunur.
