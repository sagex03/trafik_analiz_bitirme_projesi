# Ters yön hata incelemesi — 25 Aralık 2026

## Ne ölçüldü?

İsteğe bağlı kamera yön referansı, normal trafik içeren altı ayrı OTA penceresiyle
oluşturuldu. Sonra 27 farklı pencerede sağlayıcının YOLOv8 kutu ve takip
kimlikleri üzerinde test edildi. Etiketli yedi ters yön olayından dördü zaman
ve araç kimliğiyle eşleşti; üçü kaçtı. Altı alarm kaynak etiketleriyle eşleşmedi.
Bu **4 TP / 6 eşleşmeyen alarm / 3 FN** ve yaklaşık F1 **0,471** demektir.

Kaynağın etiketleri bütün videonun eksiksiz insan incelemesinden gelmiyor.
Bu nedenle eşleşmeyen her alarmın gerçekten yanlış olduğu kanıtlanamaz.
Sonuç, uygulamanın YOLO26s ve ByteTrack ile uçtan uca başarımı da değildir.

## Kaçan üç olayın ortak nedeni

| Kamera ve pencere | Etiketli olayın saniyeleri | Destekli hareket örneği | Normal akışla aynı yönde | Normal akışa ters |
|---|---:|---:|---:|---:|
| S 116th St, 4 | 29,96–46,08 | 157 | 147 | 0 |
| S Medical Dr, 0 | 29,95–47,78 | 68 | 68 | 0 |
| S Medical Dr, 5 | 29,96–39,57 | 42 | 23 | 1 |

Bu sayılar araç merkezinin kısa aralıklı hareket örnekleridir; 10 Hz kayıt
aralığına dayanır. Kural, kameranın aynı bölgesinde önceden gözlenen normal
akıma ters yönü arar. Bu üç etiketli olayda o kuralın aradığı karşıtlık olay
süresince ya hiç yok ya da tek örnekte var. Yasal şerit yönü, dönüş kısıtları
ve rota bilgisi olmadan süre/benzerlik eşiğini düşürmek güvenilir çözüm değildir.

## Eşleşmeyen altı alarm

- Dördü yayımlanmış ters yön etiketi bulunmayan ayrı pencerelerdeydi.
- İkisi S 116th St pencere 4'te, **aynı etiketli aktörün** 21,9–22,8 ve
  23,1–25,0 saniyelerinde üretildi. Kaynak etiketi 29,96 saniyede başlıyor.
  Zaman aralığı eşleşmediği için iki alarm ayrı sayıldı. Bu, etiketin yanlış
  başladığını veya alarmın doğru olduğunu tek başına kanıtlamaz.

## Sonraki doğrulama gereği

Aynı kameranın gerçek şerit/rota yönünü gösteren bağımsız yol bilgisi ve tüm
seçili aralıkların insan tarafından tam incelenmiş olay etiketleri gerekir.
Bu kanıt gelmeden test penceresindeki eşikleri değiştirip daha yüksek F1
bildirmek doğru olmaz. Üretim kuralı bu incelemede değiştirilmedi.

Olay düzeyindeki yeniden üretilebilir kayıt:
`data/evaluation/ota_risk/reference_flow_error_audit.json`.
Tekrar çalıştırma: `.venv/bin/python scripts/audit_reference_flow_errors.py`.

## 25 Aralık ek kontrol: görüntü yarılarına dayalı kural

Bu bölüm yukarıdaki isteğe bağlı kamera referansı ölçümünden **ayrıdır**.
Görüntü yarılarına dayalı varsayılan kural, bir araç uzun süre görünmediğinde
bu boşluğu gözlenmiş iz süresine katıyordu. Artık her kimlik için en uzun
kesintisiz gözlem parçasıyla karar veriyor; 0,5 saniyeyi aşan boşluklar parçaları
ayırıyor. Yazılım senaryosunda gerçekten gözlenen sürekli ters hareket alarm
verdi, iki kısa görünüm arasındaki uzun boşluk alarm vermedi.

Aynı 33 OTA test penceresinde 1080p ölçüm **0 eşleşen / 31 eşleşmeyen / 7
kaçırılan** durumundan **0 / 18 / 7** durumuna geçti. Kaldırılan 13 alarm
S 116th St kamera kayıtlarının 7 ve 11 numaralı pencerelerindeydi. Bu değişim,
iz parçalarının baskın yön hesabını da etkiler; kaldırılan alarmların fiziksel
olarak yanlış olduğu bağımsız insan incelemesiyle doğrulanmadı. Kaynak etiketleri
kısmi, sağlayıcı izleri YOLOv8 çıktısıdır. Eşikler etikete göre ayarlanmadı;
yedi etiketli olayın hiçbiri bulunmadı. Güncel kayıt
`data/evaluation/ota_risk/normalized_metrics.json` dosyasındadır.

Kısıtlı komut ortamında CUDA aygıtı görünmedi. Yetkili sistem ortamında
RTX2050 ve sürücü görüldü; gerçek Streamlit yükleme/251 kare analiz testi
GPU ile geçti (46,41 uçtan uca FPS, tek koşu). Kurulum veya CPU'ya gizli
geçiş yapılmadı. Bu hız ölçümü risk doğruluğu anlamına gelmez.

## 25 Aralık ek kontrol: karşılaştırma tablolarının yenilenmesi

Varsayılan kural değiştikten sonra web'deki OTA karşılaştırma JSON'u önceki
31 eşleşmeyen alarmı göstermeye devam ediyordu. 33 pencere ölçümüyle yeniden
hesaplandı: güncel varsayılan sonuç **0 eşleşen / 18 eşleşmeyen / 7 kaçırılan**.
Ayrı 27 pencerelik kamera referansı karşılaştırmasında aynı varsayılan yöntem
**0 / 15 / 7**; önceki kayıt **0 / 21 / 7** idi. Farklı pencere sayılarındaki
15 ve 18 birbiriyle doğrudan karşılaştırılmamalıdır. Kamera referansının sonucu
aynı **4 / 6 / 3** kaldı.

Web arayüzü artık karşılaştırma dosyasının güncel uygulama ve temel OTA ölçümüyle
SHA256 eşleşmesini kontrol ediyor. Eşleşme yoksa eski tabloyu göstermeyip
yeniden hesaplama uyarısı veriyor. Gerçek Streamlit bileşen testinde güncel
0/18/7 ve 27 pencere için 0/15/7 ile 4/6/3 tabloları görüldü.
