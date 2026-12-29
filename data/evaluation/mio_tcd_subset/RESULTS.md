# MIO-TCD trafik kamerası nesne tespit karşılaştırması

## Kapsam

MIO-TCD Localization'ın resmî 110.000 etiketli eğitim görüntüsü kullanıldı. Görüntüler sabit seed `20261216` ile görüntü bazında 88.000 calibration havuzu ve 22.000 değerlendirme holdout'una ayrıldı; bu çalışma için model eğitimi/eşik seçimi yapılmadı. Resmî test bölümü ground-truth etiketi sağlamadığı için kullanılmadı. Kaynak anotasyon CSV'sinde 351.549 nesne satırı var.

Beş hedef sınıf holdout'ta: 46.614 car, 2.119 bus, 1.399 pedestrian, 375 motorcycle ve 13.429 truck kutusu. Articulated truck, pickup truck, single unit truck ve work van `truck` olarak birleştirildi. Resmî MIO-TCD kodundaki küçük/belirsiz `motorized_vehicle` kuralı yalnızca IoU≥0,50 örtüşen car/bus/truck tahminlerini yok sayar. Bicycle ve non-motorized vehicle hedef sınıf değildir.

İki yerel COCO ağırlığı aynı 22.000 görüntüde RTX 2050 üzerinde FP16, batch 4, 640 piksel giriş ile çalıştırıldı. AP@50, sınıf bazlı greedy eşleştirme ve 101-nokta interpolasyonu ile IoU=0,50'de; P/R/F1 güven eşiği 0,25'te hesaplandı.

## Sonuçlar

| Model | mAP@50 | Model değerlendirme hızı | Süre |
|---|---:|---:|---:|
| YOLO26s | 0,333 | 71,26 görüntü/sn | 308,74 sn |
| RT-DETR-L | **0,493** | 26,01 görüntü/sn | 845,93 sn |

| Sınıf | GT kutusu | YOLO26s AP@50 | RT-DETR-L AP@50 | YOLO F1 @0,25 | RT-DETR F1 @0,25 |
|---|---:|---:|---:|---:|---:|
| Otomobil | 46.614 | 0,553 | **0,709** | **0,569** | 0,480 |
| Otobüs | 2.119 | 0,511 | **0,729** | **0,514** | 0,457 |
| Yaya | 1.399 | 0,185 | **0,292** | **0,295** | 0,213 |
| Motosiklet | 375 | 0,126 | **0,305** | 0,193 | **0,274** |
| Kamyon | 13.429 | 0,290 | **0,432** | 0,364 | **0,403** |

RT-DETR-L'nin bu holdout mAP'i daha yüksek, YOLO26s ise yaklaşık 2,7 kat hızlıydı ve eşik 0,25'te otomobil/otobüs/yaya F1'i daha yüksekti. İki modelde de küçük sınıfların F1'i düşüktür; özellikle motosiklet ve yaya için hata düzeltmesi gerekir. Dolayısıyla mAP ölçüm maddesi gerçek trafik kamera etiketli veride karşılanmıştır, fakat sonuçlar model kalitesinin yeterli olduğunu kanıtlamaz.

## YOLO26s giriş boyutu deneyi

Aynı 22.000 holdout görüntüsünü, aynı etiketleri, IoU=0,50 AP yöntemini ve P/R/F1 için güven eşiği 0,25’i koruyarak YOLO26s’i 1280 px girişte yeniden ölçtüm. 640 px koşusu batch=4, 1280 px koşusu RTX 2050’nin 4 GB belleğine sığması için batch=1 kullandı. Bu yüzden aşağıdaki hızlar doğrudan karşılaştırılmamalıdır; sınıf metrikleri aynı holdout ve eşiklere dayanır.

| Sınıf | AP@50 640 px | AP@50 1280 px | F1 640 px | F1 1280 px |
|---|---:|---:|---:|---:|
| Otomobil | 0,553 | 0,282 | 0,569 | 0,313 |
| Otobüs | 0,511 | 0,108 | 0,514 | 0,191 |
| Yaya | 0,185 | 0,105 | 0,296 | 0,190 |
| Motosiklet | 0,126 | 0,028 | 0,193 | 0,045 |
| Kamyon | 0,290 | 0,148 | 0,364 | 0,229 |
| **Beş sınıf mAP@50** | **0,333** | **0,134** | — | — |

Bu testte 1280 px giriş çözünürlüğü beş sınıfın tamamında daha düşük AP@50 ve F1 verdi; 640 px mAP’i yaklaşık 2,48 kat yüksek çıktı. Özellikle motosiklet recall’ı 0,133’ten 0,024’e, yaya recall’ı 0,284’ten 0,136’ya düştü. Bu nedenle uygulamanın ilk-kare ve tam-video YOLO/RT-DETR çağrıları 640 px’e ayarlandı. Bu, MIO-TCD holdout’una dayalı karar olup son kullanıcı videolarında görsel kontrolün yerini tutmaz.

Yüksek çözünürlük makine sonucu [`model_comparison_imgsz_1280_yolo26s.json`](model_comparison_imgsz_1280_yolo26s.json) içinde; yeniden üretmek için: `.venv/bin/python scripts/evaluate_mio_tcd.py --batch 1 --imgsz 1280 --model yolo26s`.

## Sınırlar ve yeniden üretme

Bu holdout görüntü bazında ayrıdır; MIO-TCD CSV'sinde kaynak kamera/video grubu bilgisi olmadığı için kamera-bağımsız bölünme değildir. Motosiklet kutuları yayımlanmış sınıf sınırını kullanır; her sürücünün kutuya dahil olup olmadığı ayrıca görsel audit gerektirir. MIO-TCD algılama anotasyonları IDF1/HOTA veya risk olay doğruluğu sağlamaz. Hız yalnız model tahmin/preprocess hattının ölçümüdür; web uygulamasının takip+encode FPS'i değildir.

Tam komut: `./.venv/bin/python scripts/evaluate_mio_tcd.py`. Yeniden üretilebilir holdout, sınıf eşlemesi ve ayrıntılı kutu sonuçları [`model_comparison.json`](model_comparison.json) dosyasındadır. Veri kaynağı ve lisans [`ham veri notlarında`](../../raw/mio_tcd/README.md) açıklanır.
