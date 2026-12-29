# İkinci sahnede motosiklet IDF1 pilotu

Bu değerlendirme `traffic_video4.mp4` (1920×1080, 29.97 kare/sn) videosundaki scooter ve sürücüsünü tek `motorcycle` nesnesi kabul eder. `predictions.json`, uygulamanın tam video analizinden otomatik kaydedilen takip tahminleridir. `frames/images/` içindeki sekiz örnek kare ilk görünme/ID değişimi ile sonraki iz bölümünü kapsar; manifestte indeks ve zamanlar bulunur.

## Sonuç

`idf1_result.json`, IoU 0,50 eşiğinde 8 yer-gerçeği örneği ve 8 YOLO tahmini için **IDTP=7, IDFP=1, IDFN=1, IDF1=0,875** verir. İlk karede tahmin edilen ID 124, hemen sonraki karede ID 128'e geçiyor; kalan örneklerde ID 128 korunuyor. Mevcut kısa iz birleştirme kuralı başlangıçta 1,60 kutu boyutu oranı sınırı nedeniyle iki izi birleştirmiyordu. Kodda sınırı 1,75 yaptım; hareket uzaklığı ve tahmini IoU kapıları korunuyor. Her iki videodaki kayıtlı tahminlerde bu değişiklik yalnızca bu bir ek eşleşmeyi üretti. Güncel fonksiyonu kaydedilmiş tahminlere uygulayınca ID 124, ID 128 ile birleştirildi. 295–375 karelerindeki yedi karede IDF1=1,00 oldu. 294. karede kutu IoU’su 0,50’nin altında kaldığı için sekiz karelik genel pilot IDF1=0,875 olarak kaldı. Ardından uygulamanın güncel koduyla 938 karenin tamamı RTX 2050 üzerinde yeniden analiz edildi (16,05 kare/sn uçtan uca); uygulama 6 yerine 5 motosiklet ID’si kaydetti. Gerçek çalıştırmanın `predictions.json` dosyasında ID 124, hem 294 hem 295. karede korunuyor.

IDF1 sonuç JSON'larına HOTA, DetA ve AssA da eklendi (0,05–0,95 IoU eşiklerinin ortalaması). Değerlendirici resmî TrackEval referansındaki küresel iz hizalamasını uygular. Bu seçilmiş sekiz karede YOLO26s HOTA=0,6032, RT-DETR-L HOTA=0,3941 verdi. RT-DETR-L IDF1=0,4828'dir. Yaklaşık çizilmiş tek motosiklet anotasyonu bağımsız ikinci kişiyle kontrol edilmedi; bu değerler tam video/genel başarı ölçümü değildir.

## YOLO26s / RT-DETR-L karşılaştırması

İki model aynı 31 saniyelik videonun 938 karesini tam Streamlit hattında RTX 2050'de işledi. YOLO26s 16,05, RT-DETR-L 4,62 kare/sn uçtan uca çalıştı. Sekiz elle etiketli motosiklet karesindeki IDF1:

| Model | Tahmin | IDTP | IDFP | IDFN | IDF1 |
|---|---:|---:|---:|---:|---:|
| YOLO26s | 8 | 7 | 1 | 1 | **0,8750** |
| RT-DETR-L | 21 | 7 | 14 | 1 | 0,4828 |

RT-DETR-L kaydedilmiş motosiklet güven puanlarında eşik taraması yapıldı. İlk 8 saniyelik sahnede en yüksek IDF1'i veren 0,20 eşiği bu ikinci sahnede sonucu değiştirmedi (0,4828). İkinci sahnede 0,50 eşiği IDF1'i 0,6667'ye çıkardı; ancak ilk sahnedeki bütün gerçek motosiklet eşleşmelerini sildi (IDF1=0). Dolayısıyla sahneler arasında genellenen bir güven eşiği bulunmadı ve uygulama varsayılanını değiştirmedik. Bu, kayıtlı kutuları çevrimdışı süzme denemesidir; gerçek inference confidence ayarını değiştirmez. Eşik taraması yeni TrackEval-uyumlu IDF1 hesabıyla yeniden üretildi.

Bu karşılaştırma tek kamera/tek sınıf ve 8 seçilmiş kareyle sınırlıdır; model geneli başarı sıralaması değildir. İkinci anotatör incelemesi ve daha geniş HOTA/IDF1 kümesi gerekir. Tüm sahne/sayılar [`tracking_model_comparison.json`](../tracking_model_comparison.json) içinde.

Kutu koordinatları görüntü üzerinden yaklaşık elle çizildi ve görsel incelemede düzeltildi. Bu anotasyonlar henüz ikinci anotatör tarafından kontrol edilmedi. Sekiz kare tek motosikletin tek sahnedeki izinden seçilmiştir; bu IDF1 değeri bütün video, başka motosikletler veya proje geneli performans anlamına gelmez. Bu örnek mAP/HOTA ölçümü değildir.

## Dosyalar

- `predictions.json`: önceki uygulama çalıştırmasından video boyunca kaydedilen tahminler.
- `predictions_rtdetr-l.json`: aynı videonun RT-DETR-L tahminleri; YOLO dosyasından ayrıdır.
- `ground_truth.json`: seçilen kareler için yaklaşık elle çizilmiş referans kutuları.
- `idf1_result.json`: ilk pilot sonucu.
- `idf1_rtdetr-l_result.json`: RT-DETR-L tahminlerindeki aynı karelerin IDF1 sonucu.
- `idf1_result_relinked_continuation.json`: ilk kareyi dışarıda tutan yedi karelik ID devamı ölçümü.
- `frames/manifest.json` ve `frames/images/`: kare indeksleri, zamanları ve kaynak görüntüler.

Yeniden hesaplamak için proje kökünden:

```bash
.venv/bin/python scripts/evaluate_tracking_sample.py \
  --ground-truth data/evaluation/traffic_video4_tracking/ground_truth.json \
  --predictions data/evaluation/traffic_video4_tracking/predictions.json \
  --iou 0.5 \
  --output data/evaluation/traffic_video4_tracking/idf1_result.json
```
