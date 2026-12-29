# Trafik Analiz Sistemi — adım adım kullanım kılavuzu

Bu kılavuz, bu bilgisayardaki mevcut proje içindir. Paketler ve modeller daha
önce kurulmuştur; ilk test için yeniden kurulum gerekmez.

## 1. Uygulamayı aç

Önce tarayıcıda şu adresi aç:

http://127.0.0.1:8501/

“Trafik Analiz Sistemi” görünüyorsa uygulama zaten çalışıyor; 3. adıma geç.
Bu adres bilgisayarının içindeki uygulamaya aittir.

Sayfa açılmazsa uygulamalar menüsünden **Terminal** aç. Çoğu Linux masaüstünde
Ctrl+Alt+T kısayolu da kullanılabilir. Aşağıdaki iki satırı sırayla çalıştır:

```bash
cd "/home/ghost/Documents/Sunumlarim_Odevlerim/Donem_1_Sinif_4/BilgisayarUygulamalariI-II/trafik_analiz"
bash baslat.sh
```

Her satırdan sonra Enter'a bas. Başlatıcı mevcut sanal ortamı, paketleri,
FFmpeg araçlarını ve GPU'yu kontrol eder; otomatik kurulum yapmaz.

Beklenen çıktılar:

- `GPU: NVIDIA GeForce RTX 2050`
- Uygulama açıksa `Uygulama zaten çalışıyor: http://127.0.0.1:8501/`
- Yeni başlatıldıysa Streamlit'in aynı yerel adresi gösteren mesajı.

Ardından tarayıcıdan adresi aç. Sunucuyu bu terminalde başlattıysan terminali
açık bırak; bu terminalde Ctrl+C sunucuyu durdurur. “Zaten çalışıyor” mesajı
aldıysan sunucu başka bir oturumda çalışmaktadır.

## 2. Sanal ortamı kendin etkinleştirmek istersen

Sanal ortam, bu projeye ait Python paketlerini birlikte tutan `.venv` klasörüdür.
`baslat.sh` bunu zaten kullanır; ayrıca etkinleştirmek zorunda değilsin.
Elle çalıştırmak istersen proje klasöründe:

```bash
source .venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Komut satırının başında genellikle `(.venv)` görünür. Çıkış sırası:

1. Bu terminalde çalışan Streamlit'i Ctrl+C ile durdur.
2. `deactivate` yazıp Enter'a bas; sanal ortamdan çıkarsın.

Tarayıcı sekmesini kapatmak sunucuyu durdurmaz. Aynı anda iki kez sunucu açmana
gerek yoktur.

## 3. Canlı kamerayı dene

1. Sol menüde **Canlı MOBESE kamerası** seçili kalsın. Tokat Atatürk Köprüsü
   otomatik bağlanır.
2. Video üstünde takip kimlikleri, sol/sağ geçişler, son risk olayları, GPU
   ve işlenen FPS görünür. Kırmızı yakınlaşma, turuncu ani durma, mor ters yöndür.
3. Başka kamera için **Kamera → Başka HLS yayını** seç. Kamera adını ve doğrudan
   HTTPS `.m3u8` adresini girip kaydet.
4. **Sol ve sağ yol bölgelerini ayarla** bölümünde sürgülerle çizgileri
   önizle. İzinli yönleri seçip kaydetmek yeni bir sayım başlatır.
5. **Bağlantıyı yenile** aynı oturumun sayaçlarını korur. **Canlı takibi durdur**
   düğmesinden sonra birleşik JSON raporunu indirebilirsin.

## 4. Kendi videonu yükle

1. Sol menüden **Bilgisayarımdan yükle** seç ve MP4, MOV veya AVI yükle.
2. Analiz otomatik başlar. Yüzdeyi ve işlenen kareyi izle. Gerekirse
   **Analizi durdur** düğmesini kullan.
3. Tamamlanınca işaretli videoyu izle ve **Kutulu videoyu indir** ile MP4'ü al.
   Tespit ve takip, geçiş ve yön, yoğunluk ve risk olayları birleşik JSON'da yer alır.

## 5. Modelleri nereden görebilirsin?

**Nesne tespit modeli** açılır kutusu, o analizde kullanılacak modeli belirler:

| Seçenek | Ne yapar? | İlk test için |
|---|---|---|
| YOLO26s | Otomobil, kamyon, otobüs, motosiklet ve yayayı tespit eder | Bununla başla |
| RT-DETR-L | Aynı sınıflar için alternatif dedektördür; daha ağır çalışabilir | Aynı videoda ikinci deneme |

**MIO-TCD trafik kamerası karşılaştırması** bölümünde iki modeli aynı
etiketli veri üzerinden karşılaştırabilirsin.

Proje klasöründe `yolo26s.pt` ve `rtdetr-l.pt` model ağırlıkları bulunur.
`yolo26n.pt` dosyası da vardır, ancak mevcut arayüzün model seçenekleri arasında
değildir. `.pt` dosyaları model ağırlıklarıdır; model seçimi arayüzden yapılır.

**ByteTrack** tespit edilen nesneleri kimlikleriyle takip eden algoritmadır;
YOLO/RT-DETR yerine seçilen bir nesne tespit modeli değildir. Mevcut takip
hattında ByteTrack kullanılır. Risk puanları ise hareket, yakınlaşma ve yön
kurallarıyla hesaplanır; ayrı bir eğitilmiş “kaza yapay zekâsı” modeli yoktur.

## 6. İki modeli adil karşılaştır

1. Aynı videoyu YOLO26s ile analiz et; videoyu ve birleşik JSON raporunu indir.
2. Dosyaları örneğin `test_yolo26s.mp4` ve `test_yolo26s.json` diye yeniden adlandır.
3. Modeli RT-DETR-L yap. Çizgi, ayırıcı ve diğer seçenekleri aynı tut.
4. Analiz yeni modelle otomatik başlar. Çıktıları ayrı adla indir.
5. Aynı araç/yaya anlarını karşılaştır: kaçırılan nesne, yanlış sınıf,
   motosiklete ikinci yaya kutusu, değişen kimlik ve işlem hızı.

Bir modelin kendi güven puanı, projenin doğruluk yüzdesi değildir. Gerçek
doğruluk metriği için bağımsız doğru etiketler gerekir.

## 7. Çizgileri ve yoğunluk aralığını ayarla

- **Yatay sayım çizgisinin yüksekliği:** yüzde artarsa çizgi aşağıya iner;
  azalırsa yukarı çıkar. Araçların net göründüğü ve geçtiği bir yer seç.
- **Sayım çizgisini iki uçtan hizala:** eğik çizgi gerekiyorsa aç. A ve B
  koordinatlarını önizlemeye göre ayarla; A solda, B sağda olmalıdır.
- **Sol ve sağ şerit ayırıcı konumu:** görüntüde sol/sağ bölümü ayıran konumdur.
  Sol turkuaz, sağ mor gösterilir. Bu, otomatik gerçek şerit haritası değildir.
- **Trafik yoğunluğu zaman aralığı:** ilk kısa testte 10 saniye uygundur.
  Kısa videoda bir veya birkaç zaman dilimi görülmesi normaldir.

Çizgi, ayırıcı, yoğunluk aralığı, kayıt saati veya kalibrasyon değiştiğinde
eski analiz ve rapor temizlenir. Analiz geçerli yeni ayarlarla otomatik başlar.

## 8. Sonuçları nasıl yorumlamalısın?

| Ekrandaki bilgi | Anlamı |
|---|---|
| `oto #12`, `moto #21` gibi etiket | Sınıf ve o analizdeki takip kimliği |
| Sanal çizgi geçiş sayımı | Çizgiden geçen takiplerin yönlü sayımı |
| Tahmini trafik yoğunluğu | Zaman aralığında kare başına ortalama görünen araç sayısı |
| Hareket (piksel/sn) | Görüntü üzerindeki hareket; doğrudan km/sa değildir |
| Ani durma / ters yön / yakınlaşma | Otomatik olay adayları; video üzerinden incelenmelidir |
| 0–100 yakınlaşma puanı | Yaklaşık sıralama puanı; kaza olasılığı yüzdesi değildir |
| Analiz hattı hızı | Programın işleme FPS'i |

Video bilgisindeki **Kare hızı**, kaydın FPS'idir. Sonuçtaki **Analiz hattı hızı**
programın işleme hızıdır; bu iki sayı farklı şeyleri anlatır.

Park hâlindeki bir araç tespit edilebilir, ama çizgiyi geçmedikçe geçiş sayısına
eklenmez. Aynı aracın kimliği değişirse sayım da etkilenebilir. Yoğunluk grafiği
ile geçen araç sayısı aynı ölçü değildir.

Saatlik gerçek zaman görmek için **Kayıt başlangıç tarih ve saatini biliyorum;
gerçek saat dilimlerine grupla** seçeneğini açıp kaydın başlangıcını gir.
Uygulama videodaki saat yazısını otomatik okumaz. Sekiz saniyelik kayıt tek
saatlik sütunda görünebilir; bu bir hata değildir.

## 9. Çıktıları indir

Analiz tamamlandıktan sonra:

- **Kutulu videoyu indir:** `trafik_tespit_sonucu.mp4`.
- **Birleşik analiz raporunu indir (JSON):** `trafik_analiz_raporu.json`;
  sayım, yoğunluk, hareket, risk ve kullanılan ayarların ana raporu.

Dosyalar tarayıcının indirme ayarına göre kaydolur; çoğu durumda İndirilenler
klasörüne gider. Farklı denemeleri model/video adıyla ayırarak sakla.

## 10. Küçük veya uzak yayaları denemek istersen

Motosiklet sürücüsü “yaya” görünüyorsa YOLO26s ile **Tüm nesneleri 1280 px
çözünürlükte ara (daha yavaş)** seçeneğini açıp tam analizi yeniden çalıştır.
26 Aralık'ta gerçek videonun iki saniyelik motosiklet kesitinde 640 px modu
0 motosiklet/28 yaya karesi, 1280 px modu 36 motosiklet/0 yaya karesi verdi.
Bu yalnız o sahnenin kontrolüdür; tüm videolarda doğru olacağı anlamına gelmez.
İşlem hızı aynı kesitte yaklaşık 20,6'dan 17,0 kare/sn'ye indi.

YOLO26s seçiliyken **Küçük/uzak yayalar için yüksek çözünürlüklü ek geçiş
(daha yavaş)** seçeneğini açıp tam analizi yeniden yapabilirsin.
Bu ek geçiş daha yavaştır; bazı kaçan yayaları bulurken yanlış tespit de ekleyebilir.
Açık ve kapalı sonuçları aynı video anlarında karşılaştır.
1280 px tüm nesne modu açıkken yalnız-yaya ek geçişi kullanılamaz.

## 11. Ölçülü yol örneği ve manuel kalibrasyon

UTFPR örnek dosyası bilgisayardan yüklendiğinde o videoya ait
yayımlanmış ölçüm alanları hazır yüklenir. Bu hazır ölçüler başka kameraya
taşınmaz. İlk testte manuel metre değerleri girmen gerekmez.

Başka bir videoda **Risk analizi için bu kameranın yol perspektifini kalibre et**
seçeneği gerçek yol köşeleri ve bilinen mesafeler içindir. Mesafeyi bilmiyorsan
ilk testte kapalı bırak. Tahminî metre değerleri gerçek saha ölçümü yerine geçmez.

## 12. Kamera yön referansı oluştur ve kullan

Bu gelişmiş seçenek isteğe bağlıdır; ilk kısa testi yapmak için zorunlu değildir.

1. Aynı sabit kameradan normal trafik yönlerini gösteren, yeterince uzun bir
   kayıt seçip tam analiz yap.
2. Sonuçlardaki **Bu kameranın normal yön referansını oluştur** bölümünü aç.
3. Kamera adını yaz ve **Bu kaydı normal trafik yönü için referans olarak
   seçiyorum** kutusunu işaretle.
4. **Kamera yön referansını oluştur**, ardından **Kamera yön referansını indir
   (JSON)** düğmesine bas.
5. Aynı kameranın başka videosunu seç. Analizden önce **Kamera yön referansı
   kullan (isteğe bağlı)** bölümüne bu JSON'u yükle.
6. Eşleşme mesajını kontrol et ve tam analizi başlat.

Yeterli bağımsız araç desteği olmayan kısa kayıttan referans oluşturulamayabilir.
Farklı/hareket etmiş kameranın referansı reddedilir; geçersiz referans yüklüyken
tam analiz kapalıdır. Dosyayı kaldırabilir veya doğru referansı seçebilirsin.
Bu referans normal gözlenen akıştır; yasal yol yönünün bağımsız doğrulaması değildir.
OTA denemesinin sonuçları proje içindeki `data/evaluation/ota_risk/`
klasöründe bulunur.

## 13. Sık karşılaşılan durumlar

| Durum | İlk yapacağın |
|---|---|
| Sayfa açılmıyor | Proje klasöründe `bash baslat.sh` çalıştır, terminal mesajını kontrol et |
| `streamlit: command not found` | Başlatıcıyı kullan veya `.venv` etkinleştirip `python -m streamlit run app.py` çalıştır |
| GPU erişilemiyor | Doğru proje ortamında olduğunu kontrol et; hata metnini kaydet, sürücü/paketleri hemen yeniden kurma |
| Analiz düğmesi kapalı | Video bilgileri, GPU satırı, çizgi geçerliliği ve yüklenen yön referansı hatalarını kontrol et |
| Başka model seçince sonuçlar kayboldu | Yeni model için tam analizi yeniden çalıştır |
| Çizgiyi değiştirdim, sonuç temizlendi | Bu beklenen davranıştır; yeni ayarla tam analizi yeniden başlat |
| Nesne kaçırılıyor / ID değişiyor | Video adını, modeli ve saniyesini not et; hatayı kutulu videoda kontrol et |
| Risk adayı gerçekte tehlikeli görünmüyor | Yanlış/eksik aday ihtimali var; risk kuralları hâlâ sınırlı doğrulukta |

İstersen GPU'yu proje klasöründe bu komutla da kontrol edebilirsin:

```bash
.venv/bin/python -c "import torch; print('GPU erişimi:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU erişilemiyor')"
```

## 14. İlk test için kısa kontrol listesi

- Video önizlemesi açıldı mı, RTX2050 satırı göründü mü?
- Tam video bitti mi ve işlenen kare sayısı yazdı mı?
- Görünen bir aracı takip ederek aynı kimliğin korunmasını kontrol ettin mi?
- Motosiklet/sürücü/yolcuya gereksiz ikinci yaya kutusu çıkıyor mu?
- Yürüyen yaya kayboluyor mu; park aracı tespit ediliyor mu?
- Çizgiyi geçen birkaç aracı elle sayıp tabloyla karşılaştırdın mı?
- Kutulu video ve birleşik JSON raporu indirilebildi mi?

Hata bildirirken şu biçim yeterli:

```text
Video: ...
Model: YOLO26s / RT-DETR-L
Ek yaya geçişi: açık / kapalı
Kamera yön referansı: var / yok
Sorunun zamanı: ... saniye
Beklediğim: ...
Gördüğüm: ...
```

## 15. Proje belgeleri

`PROJE_GUNLUGU.md`: yapılan işler. `TESLIM_RAPORU.md`: teslim kapsamı ve açık
noktalar. `INCELEME_2026-12-25.md`: son kısa inceleme. `KABUL_KONTROL_LISTESI.md`:
doğrulanmış ve açık kabul maddeleri. Bu kılavuz, önceki sabit teslim ZIP'inin
dışında ayrıca hazırlanmıştır.

## 26 Aralık güncellemesi: ters yön kapsam uyarısı

Sonuçlarda **“bazı bölgeler değerlendirilemedi”** yazarsa bu bölgeler için
araç akışının ortak yönü yeterince belirlenememiştir. **Alarm yok** ifadesini
**ters yönde araç yok** diye yorumlama. Özellikle döner kavşak ve dönüşlerde
görüntünün sol/sağ yarısı tek bir şerit yönünü temsil etmeyebilir. Birleşik
JSON raporundaki `ters_yon_kapsam_ozeti` aynı sınırı kaydeder. Gerçek yolun
yasal yönü veya aynı kameradan yeterli normal akış kaydı olmadan bu bölgede
kesin karar verilmez.
