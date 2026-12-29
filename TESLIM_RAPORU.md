# Trafik Analiz Sistemi — teslim durumu

25 Aralık 2026. Bu teslim çalışan araştırma prototipini, kaynak kodunu ve ölçüm
kanıtlarını içerir. **Gerçek trafikte bütün başarı kriterlerinin %100 doğrulandığı
iddia edilmez.** Risk doğruluğu ve bazı sınıflarda genelleme hâlâ sınırlıdır.

## Başlatma

Proje klasöründe terminal açıp:

```bash
bash baslat.sh
```

Başlatıcı mevcut `.venv`, paketler, FFmpeg ve NVIDIA GPU'yu kontrol eder.
Kurulum yapmaz; GPU yoksa CPU'ya geçmez. Uygulama zaten çalışıyorsa adresini
gösterir: http://127.0.0.1:8501/

## Kullanım

1. Örnek video seçin veya kendi MP4/MOV/AVI dosyanızı yükleyin.
2. Modeli seçin; sayım çizgisini ve sol/sağ ayırıcıyı görüntüye göre ayarlayın.
3. “Tüm videoda nesne tespiti ve takibi yap” düğmesine basın.
4. İşlenmiş videoyu, yoğunluk/yön/olay tablolarını ve JSON raporunu indirin.
5. Aynı kameradan daha iyi yön referansı için normal trafik içeren bir kaydı
   analiz edin. Sonuçlardaki “Bu kameranın normal yön referansını oluştur”
   bölümünden JSON alın. Sonraki kayıtta “Kamera yön referansı kullan” bölümüne
   yükleyin. Farklı veya yeri değişmiş kamera görünümü reddedilir. Kısa kayıtta
   yeterli araç desteği bulunmazsa daha uzun normal bir kayıt gerekir.

## Gereksinim karşılığı

| İstenen | Teslim edilen işlev |
|---|---|
| Otomobil, kamyon, otobüs, motosiklet, yaya | YOLO26s / RT-DETR-L; sürücü-yolcu birleştirme filtreleri |
| Nesne kimliklerinin takibi | ByteTrack, zamansal filtreler, kare bazlı takip JSON'u |
| Sayı, yön, yoğunluk | Yönlü sayım çizgisi, sol/sağ bölüm, zaman aralığı ve saatlik grafikler |
| Ani durma, ters yön, tehlikeli yakınlaşma | Üç aday türü; göreli hareket/TTC; isteğe bağlı yol kalibrasyonu ve kamera yön referansı |
| Saatlik görselleştirme | Kayıt başlangıcına göre yoğunluk ve üç risk türünün ayrı gösterimi |
| Model karşılaştırması | Aynı veri üzerinde mAP, takip ölçümleri ve FPS raporları |
| Web uygulaması | Streamlit, video yükleme, MP4/JSON indirme, zorunlu GPU |

## Ölçülen sonuçlar ve sınırları

- **mAP@50:** MIO-TCD, sabit 22.000 görüntü holdout, beş sınıf: YOLO26s 0,3327;
  RT-DETR-L 0,4934. Kamera grupları bilinmediğinden kamera-bağımsız test değildir.
- **Takip:** UA-DETRAC, 1.490 kare/44 araç izi: IDF1 0,8016, HOTA 0,6913.
  CADP, 221 kare/20 görünür iz: uygulama IDF1 0,7232, HOTA 0,6468.
  Bunlar bütün sınıflar ve kullanıcı kameraları için genellenebilir kabul değildir.
- **Kamera yön referansı:** iki OTA kamerasında üç normal dakika ile ayrı
  referans kuruldu; 27 başka pencere değerlendirildi. 7 ters yön olayının 4'ü
  bulundu: 4 TP / 6 FP / 3 FN, precision 0,400, recall 0,571, F1 0,471.
  Aynı testte önceki yöntem 0 TP / 21 FP / 7 FN verdi. Kaynakta model-sıralı
  adaylar insan tarafından etiketlendiği için bu ölçümler yaklaşıktır; girdi
  sağlayıcının YOLOv8 izleridir, bizim hattımızın uçtan uca F1'i değildir.
- **Diğer risk kuralları:** OTA'da uygulama eşiği30 ve zaman IoU≥0,1 ile
  etkileşim F1≈0,0083; sert fren vekili F1=0. Bu sonuçlar yetersizdir. Sert fren
  etiketi tamamen durma yer-gerçeği değildir. Puanlar kaza olasılığı değildir.
- **Yol ölçeği:** yayımlanmış UTFPR 2,0×4,8 m alanlarıyla, 9 sensör referansının
  8'i eşleşti; bu 8 araçta hız MAE 1,14 km/sa. Başka kameraya uygulanamaz.
- **GPU:** RTX2050 üzerinde 251 kare/720p tam işlem kontrolü yaklaşık45,7 FPS;
  farklı çözünürlük/model/video için aynı FPS garanti edilmez.

## Son kontroller

- Farklı çözünürlüklerde risk eşiklerinin tutarlılığı doğrulandı.
- Kamera referansı JSON doğrulaması, başka kamera ve kamera hareketi reddi,
  kimliklerin farklı videolarda yeniden başlaması, bozuk dosyada eski sonuçların
  temizlenmesi ve gerçek Streamlit yükleme/kaldırma akışı kontrol edildi.
- Referanslı GPU analizinde 30 gerçek kare işlendi; kullanılan yön referansı
  takip JSON'una ve ana rapora kayıpsız aktarıldı.
- Yön referansı oluşturma/indirme bileşeni ayrıca sınandı. Yazılım testlerindeki
  yapay yörüngeler gerçek trafik doğruluğu olarak raporlanmadı.

## Paketin içeriği

`teslim/trafik_analiz_kaynak_kod.zip`: uygulama, algoritmalar, mevcut paket
sürümleri, başlatıcı, yardımcı betikler, günlük ve seçilmiş ölçüm raporları.
**Videolar, model ağırlıkları, sanal ortam ve büyük veri kümeleri pakette yoktur.**
Bu bilgisayarda mevcut dosyalar kullanılır. Başka bilgisayarda README'deki ilk
kurulum ve lisans/kaynak adımları gerekir; ölçüm betiklerinin veri gereksinimleri
kendi raporlarında açıklanır. Dosyalar dışarıya gönderilmedi/yayımlanmadı.

## Kapanmamış kabul maddeleri

Üç risk tanımı için eksiksiz bağımsız zaman/nesne etiketleri; özellikle
motosiklet/kamyon ve kullanıcı kameralarında daha güçlü doğruluk; gerçek kamera
yol geometrisinin bağımsız saha doğrulaması. Bu maddeler açıkken proje “%100
doğrulanmış trafik güvenlik sistemi” olarak sunulmamalıdır.

## 25 Aralık sonraki düzeltme paketi

İlk ZIP yukarıdaki süreli teslimin değiştirilmeyen kopyasıdır. Sonraki
iyileştirmeler `teslim/trafik_analiz_kaynak_kod_v2.zip` dosyasındadır:
ayar değişince eski analiz/raporun temizlenmesi, kalıcı yeniden analiz uyarısı,
başarısız işlemde yarım sonucun kaldırılması, ters yön hata incelemesi ve
adım adım kullanım kılavuzu. Sonraki örnek analizleri ayrıca `runs/analyses/`
altına yazılır; dondurulmuş değerlendirme JSON'ları korunur.
Ters yön kuralı takip boşluklarında tahminle doldurulmuş kutuları hareket
kanıtı saymaz; bu yazılım düzeltmesi bağımsız risk doğruluğu artışı değildir.
Varsayılan ters yön kuralı uzun görünmezlik boşluklarını iz süresinden çıkarır;
33 pencerelik OTA yeniden ölçümünde etiketle eşleşmeyen alarm 31'den 18'e
indi, fakat yedi etiketli olay hâlâ kaçıyor. Ayrıntı `RISK_TERS_YON_INCELEMESI.md`.
Web'deki OTA ve ayrı kamera referansı tabloları güncel ölçümle yeniden üretildi;
temel dosya/kod SHA256 değeri uyuşmazsa eski tablo uyarıyla gizlenir.
Güncel OTA tabloları `.venv/bin/python scripts/refresh_ota_risk_reports.py`
komutuyla kurulum veya GPU model çalıştırması olmadan yeniden üretilebilir.
ROCO çatışma örneğinin kaynak/etiket uygunluk denetimi eklendi; seçilmiş pozitif
olaylar nihai risk precision/recall/F1 kabulü yerine kullanılmadı.
2,5 FPS yakınlaşma sürekliliği düzeltildi ve ROCO çiftleriyle pozitif olay
pilotu yapıldı; 89 görünür çiftte doğrulanmış eşleşme yok. Bu, açık risk kabul
maddesini kapatmaz (`ROCO_YAKINLASMA_INCELEMESI.md`).
`teslim/paket_manifestosu_v2.json` dosya
SHA256'larını ve ZIP SHA256'sını listeler. Gerçek GPU ve canlı tarayıcı kontrolü
`PROJE_GUNLUGU.md` dosyasındadır. Risk ölçümünün sınırlamaları ve açık kabul
maddeleri bu düzeltmeyle değişmedi.

25 Aralık sonraki kaynak incelemesinde resmî Roundabout-TAU yanlış yön test
klibi ayrıca indirildi; ham video büyük kaynak paketine eklenmedi. Kök neden ve
en kısa doğrulama yolu `RISK_DARBOGAZ_ANALIZI.md` dosyasındadır. Test klibinin
bulunması bağımsız nesne/zaman etiketleri veya üç tür risk F1'i demek değildir.
V2 arşivi bu inceleme notunu, indirme betiğini ve kaynak kimliği kaydını içerir.

26 Aralık'ta canlı tarayıcıdan 31 saniyelik `traffic_video4.mp4` işlendi:
938 kare, RTX2050, tek çalışmada 32,82 uçtan uca kare/sn. İşlenmiş MP4 gözle
incelendi; 27. saniyedeki motosiklet sürücüsü 640 px analizde “yaya” idi.
İsteğe bağlı tüm-nesne 1280 px modu eklendi. Aynı videodan iki saniyelik
kesitte 640 px 0 motosiklet/28 yaya karesi, 1280 px 36 motosiklet/0 yaya
karesi verdi; hız 20,61→16,96 kare/sn oldu. Bu dar sahne testi genel mAP veya
motosiklet IDF1/HOTA artışı kanıtı değildir. Varsayılan 640 px korunmuştur.
31 saniyelik ilk analiz 236 yakınlaşma bölümü ve 2 ani durma adayı üretti;
bunlar doğrulanmış tehlikeli olaylar değildir. Tam risk kabulü hâlâ açıktır.
Tam 31 saniyelik 1280 px denemesi de yapıldı: 938 kare, RTX2050,
17,59 kare/sn; sorunlu bölgede 34 motosiklet karesi ve 0 yaya karesi.
Yakınlaşma adayları 236→359 oldu; yer-gerçeği olmadan risk başarımı
artışı iddia edilemez. Bu yüzden 1280 px seçimliktir.

26 Aralık ek tanılaması: Aynı 31 saniyelik videoda YOLO26s 640/1280 px ve
RT-DETR-L 640 px ile tam GPU karşılaştırması yapıldı. Sorunlu sürücü bölgesinde
motosiklet kutusu sırasıyla 0/34/47 karede vardı; kamyon etiketli kare sayısı
3.848/5.034/16.534, yakınlaşma bölümü 236/359/736 idi. Fazla etiket veya
aday doğruluk kanıtı değildir; bağımsız motosiklet/kamyon iz ölçümü açık.
Açık yanlış yön açıklamalı resmî 9,8 saniyelik klipte araç 34 kare izlendi,
ancak sağ bölgenin yön uzlaşması %60 olduğu için alarm kaçtı. Arayüz/rapor
artık değerlendirilemeyen bölgeyi belirtiyor. Üç risk türünün bağımsız
precision/recall/F1 kabulü yapılmadı.

26 Aralık'taki hedefli pilotta aynı sabit kamera videosunun 7 ham karesi
motosiklet ve kamyon için elle etiketlendi. YOLO26s 1280 px motosiklet
IDF1/HOTA=0,714/0,508; 640 px aynı seçilmiş izde 0/0. Kamyonda
1280 px 1,000/0,815. Bu iki hedefli iz geniş kamera kabulü değildir.
Roundabout-TAU'nun 15,9 saniyelik C klibinde kaynak [1,3] saniye penceresi ve
tek görsel nesne eşlemesiyle yaklaşma pilotu yapıldı: varsayılan eşik 60
olayı kaçırdı (0TP/0FP/1FN); eşik 30 aynı olayı bulup bir ek alarm verdi
(1TP/1FP/0FN). Kaynak etiketi kaba/üretilmiş ve ikinci denetim yok; bu
projenin nihai risk F1'i değildir. `KABUL_KONTROL_LISTESI.md` kapsamı ve
`PROJE_GUNLUGU.md` tekrarlama yolunu kaydeder. İki pilot web arayüzünde
görülebilir; varsayılan model ve risk eşiği değişmedi.
