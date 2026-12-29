# OTA risk kuralları denemesi — 25 Aralık 2026

## Kaynak ve kapsam

[Starwit OTA](https://huggingface.co/datasets/starwit/overhead-traffic-anomalies),
Hanna Lichtenberg / Starwit Technologies GmbH, 2025; CC-BY-NC-SA-4.0.
Veri revizyonu `source.json` içinde sabittir. Yöntem:
[yazarın tezi](https://zenodo.org/records/17169738), bölüm 4.1 ve test etiketi şeması.

**Önemli kaynak sınırlaması:** tez, bütün videoların eksiksiz incelenmediğini;
birden çok modelin sıraladığı aday havuzunun insan tarafından etiketlendiğini
açıklar. Eksik anotasyon kalabileceği için yazarın ölçümleri de yaklaşıktır.
Etiketsiz izleri normal sayma kabulü, tüm gerçek tehlikelerin işaretlendiğini
kanıtlamaz. Bu kaynaktan `fully_reviewed=true` bağımsız referans üretilmedi.

Kaynağın YOLOv8 kutuları ve kimlikleri risk kurallarına **girdi** olarak verildi.
Bunlar tespit/takip yer-gerçeği değildir; sonuç bizim YOLO26s/ByteTrack hattının
uçtan uca F1'i değildir. Metre kalibrasyonu veya coğrafi koordinat doğruluğu da
bu deneyle onaylanmaz.

## Sabit veri seçimi ve zaman tabanı

- RangelineS116thSt ve RangelineSMedicalDr kameralarında, tahmin yapılmadan önce
  bütün etiket 19/22/23/30 kayıtları seçildi: **8 neredeyse çarpışma, 7 ters yön,
  6 sert ani fren**. Her olayın önüne/arkasına 30 saniye bağlam eklendi.
- Ayrıca her kamera için 6 sabit, yayımlanmış anomali etiketi bulunmayan normal
  kabul edilen dakika seçildi. **33 pencere, 20.888 kaynak kare, 2.190,565 sn
  (~36,5 dk)**. Kayıt günleri arasındaki boş zamanlar video sayılmadı; kaynakta
  gerçekten gözlenen, diğer pencerelerle çakışmayan dakikalara taşındı.
- Çok GB'lık iki JSON'un tamamı indirilmedi. Doğrulanmış HTTP byte-range,
  sıralı timestamp kayıtları ve önbellek kullanıldı: ~154,14 MB aralık verisi.
  Video veya ses indirilmedi. Kaynak dosya uzunluğu ve Content-Range doğrulandı.
- Kaynak yaklaşık 10 Hz'dir; milisaniye kayması/jitter ve eksik kareler vardır.
  En yakın gözlemle açık 100 ms ızgara kuruldu. Aynı hücreye gelen gözlemlerden
  en yakını tutuldu; atılan/eksik kare sayıları ve ≤50 ms hizalama hatası kaydedildi.
  Etiketlere veya kayıp kutulara interpolasyon yapılmadı. Ham kayıtlar korunur.

## Ölçüm tanımı

Referans yalnız anomaliyi yapan **bir nesnenin** kimliğini sağlar. Yakınlaşma
tahmini iki nesnelidir; eşleşme bu kaynak nesnenin tahmin çiftinde bulunmasını
arar. Diğer tarafın doğruluğunu kanıtlamaz. Etiket 18/19 tehlikeli etkileşim;
22/23 ters yön; 30 sert fren için ayrı bir vekil ölçümdür.
**Sert fren, tamamen durma etiketi değildir.**

Bir referans en çok bir alarmı eşleştirir; diğer alarmlar FP, kaçan referanslar
FN sayılır. Kaynağın -1 tespit/takip hataları kimlik ve zaman üzerinden dışlanır.
Bu FP/precision/F1 değerleri, kaynakta etiketsizlerin normal kabul edilmesine
bağlı **yaklaşık** değerlerdir; bazı eşleşmeyen alarmlar etiketsiz gerçek olay
olabilir. Bunlar nihai kabul ölçütünü kapatmaz.

Üç sabit karar noktası ayrı tutuldu; test üstünde en iyi eşik aranmadı:

1. Önceki bağımsız inceleme ekranının varsayılanı: puan60, zaman IoU≥0,1.
2. Uygulamanın gerçek aday eşiği: puan30, zaman IoU≥0,1.
3. Puan30 ve referans olayla en az bir zaman kesişmesi: ayrı olay-yakalama
   tanılaması; aralık segmentasyonu doğruluğu değildir.

## Sonuçlar ve bulunan hata

Sabit piksel eşikleri (yakınlık tabanı20px, hareket18px/sn, durma8px/sn,
ters yön12px/sn, göreli hız karesi1) görüntü boyutundan bağımsız kullanılıyordu.
Aynı normalleştirilmiş yörünge 320×180'e veya 1920×1080'e çevrilince farklı
kararlar çıkıyordu. Gürültü/mesafe eşikleri artık 1080p referansına göre kare
yüksekliğiyle ölçeklenir; metre cinsinden kalibrasyon eşiği değiştirilmez.

- Aynı 33 pencerede **olay türü, kimlikleri, zamanları ve puanı** 180p/1080p'de
  birebir eşitlendi. Önceki 1080p kararları korundu. Kanıt `comparison.json`.
- Bu bir koordinat tutarlılığı düzeltmesidir; risk F1'inin yükseldiği iddia edilmez.
  Örneğin düşük çözünürlükte yakınlık tabanının aşırı büyük kalması rastlantısal
  doğru eşleşmeler de üretiyordu. Birim hatasını bu eşleşmeleri korumak için
  bırakmak doğru değildir.
- Gerçek uygulama eşiği30 / zaman IoU≥0,1 ile yaklaşık ölçümler:

| Tür | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Tehlikeli etkileşim 18/19 | 2 | 470 | 6 | 0,00424 | 0,250 | 0,00833 |
| Ters yön 22/23 | 0 | 31 | 7 | 0 | 0 | 0 |
| Sert fren vekili30 | 0 | 111 | 6 | 0 | 0 | 0 |

Yalnız zaman kesişmesine göre ayrı olay-yakalama tanılamasında etkileşim4TP,
sert fren2TP; ters yön yine0TP. Bu daha gevşek tanım ana tablonun yerine konmadı.
Sonuçlar zayıftır; yeterli başarı varmış gibi sunulmadı.

### Reddedilen deney

Aynı konumdaki diğer izlerle yerel yön karşılaştırması denendi. Hedef iz kendi
referansına oy veremiyor; hücre başına en az4 başka iz ve %70 uzlaşma aranıyor.
7 ters yön olayı yine kaçtı; eşleşmeyen alarm31→30 oldu. Bu sınırlı değişiklik
anlamlı iyileşme sayılmadı. **Üretim koduna alınmadı.** Deneyin işlev kaydı ve
sonucu `rejected_local_flow_functions.json` / `local_flow_metrics.json` içindedir.

## Yazılım ve GPU kontrolleri

- Yaklaşma/güvenli geçiş/ani durma/ters yön alıştırmalarında 180/360/720/1080/2160p
  kararları aynı; eski180p yanlış alarmı ayrıca yeniden üretildi.
- Eşleştiricide yinelenen alarm FP ve tahmin edilmeyen olay FN sayılıyor.
- RTX2050, gerçek251kare720p: 45,67FPS; tek motosiklet ID21, 34 yaklaşma+1durma+
  2ters yön adayı ve yeni görüntü-ölçeği meta verisi JSON/MP4'e aktarıldı.
- 30 gerçek1080p karede kalibrasyonlu rapor aktarımı da geçti (13,46FPS; kısa
  başlangıç denemesi, 251kare ölçümüyle aynı performans koşulu değildir).
- Gerçek Streamlit bileşeninde yeni tablo/indirme ve önceki hazır kalibrasyon
  akışı hatasız çalıştı. Yeni paket/model eğitimi/CPU model çıkarımı yapılmadı.

## Yeniden üretme

```bash
.venv/bin/python scripts/prepare_ota_risk_pilot.py
.venv/bin/python scripts/evaluate_ota_risk_pilot.py
.venv/bin/python scripts/evaluate_ota_risk_pilot.py --normalized
.venv/bin/python scripts/evaluate_ota_risk_pilot.py --local-flow
.venv/bin/python scripts/compare_ota_risk_pilot.py
.venv/bin/python scripts/verify_risk_resolution.py
```

İlk komut kaynak veriyi önbellekler. Diğerleri aynı dondurulmuş yörüngeleri
tekrar model çıkarımı yapmadan değerlendirir. `--local-flow` üretimde olmayan
reddedilmiş kaydı yalnız tekrar üretir. Eşik taraması veya yeni eğitim başlatmayın.

Kalan somut sorun: iki görüntü yarısının baskın yönü, kavşak/dönel kavşak için
izin verilen şerit yönü değildir. Kamera/yol geometrisiyle yön tanımı ve sağlam
hareket kestirimi geliştirilmeden bu ölçümler kabul düzeyine ulaşmış sayılmaz.
Kaynak ayrıca tam-aralık bağımsız insan incelemesi yerine geçmez.

## Güncel karşılaştırma (25 Aralık 2026)

Uzun görünmezlik boşluğu düzeltmesinden sonra 33 pencere varsayılan ters yön
sonucu 0 eşleşen / 18 eşleşmeyen / 7 kaçırılan oldu. Eski 0/31/7 sayısı
tarihsel karşılaştırmadır. Ayrı 27 pencere karşılaştırmasında güncel varsayılan
yöntem 0/15/7, isteğe bağlı kamera referansı 4/6/3 verdi. Kaynak etiketleri
kısmi olduğundan eşleşmeyen alarm kesin fiziksel yanlış alarm demek değildir.

Uygulama kodu değişirse önce `evaluate_ota_risk_pilot.py --normalized`, sonra
`compare_ota_risk_pilot.py` ve `evaluate_reference_flow.py --module` komutlarını
çalıştırın. Web arayüzü temel ölçüm ve kod SHA256 değerleri uyuşmazsa eski
tabloyu göstermez.

Yalnız mevcut kayıtlı OTA girdilerini ve raporlarını doğru sırayla yenilemek
için tek komut da kullanılabilir:

```bash
.venv/bin/python scripts/refresh_ota_risk_reports.py
```

Bu komut kurulum, model eğitimi veya GPU çıkarımı yapmaz. Tarihsel temel ve
reddedilmiş yerel akış deneyi kayıtlarını değiştirmez; güncel karşılaştırma,
kamera referansı ve olay incelemesi JSON'larını yeniden üretir ve kaynak
SHA256 zincirini denetler.
