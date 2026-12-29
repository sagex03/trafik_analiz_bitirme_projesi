# VisDrone motosiklet takip tanılaması

Kaynak: [VisDrone resmî veri deposu](https://github.com/VisDrone/VisDrone-Dataset), [resmî etiket biçimi](https://github.com/VisDrone/VisDrone2018-VID-toolkit). MOT doğrulama arşivinden iki tam sekans: **417 kare, 33 motosiklet kimliği ve 4.036 motor kutusu**. GT kimliklerinde motor ile başka sınıf arasında geçiş bulunmadı.

| Sekans | Model | Giriş | GT iz/kutu | IDF1 | HOTA | IDFP | IDFN | Model takip kare/sn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| uav0000137_00458_v | yolo26s | 640 | 20/2970 | 0.2001 | 0.1527 | 286 | 2608 | 54.11 |
| uav0000137_00458_v | rtdetr-l | 640 | 20/2970 | 0.2110 | 0.1942 | 3153 | 2248 | 22.75 |
| uav0000137_00458_v | yolo26s | 1280 | 20/2970 | 0.1860 | 0.1518 | 268 | 2638 | 32.87 |
| uav0000305_00000_v | yolo26s | 640 | 13/1066 | 0.0000 | 0.0000 | 0 | 1066 | 54.71 |
| uav0000305_00000_v | rtdetr-l | 640 | 13/1066 | 0.1619 | 0.1907 | 1069 | 878 | 22.29 |
| uav0000305_00000_v | yolo26s | 1280 | 13/1066 | 0.0000 | 0.0000 | 12 | 1066 | 32.11 |

## Sonuç ve kapsam

Her iki temel modelin skorları düşüktür. YOLO ikinci tepeden görünüşte hiç takipli motor tahmini üretmedi. 1280 çözünürlüğü ilk sahnede IDF1/HOTA değerini biraz düşürdü; ikinci sahnede sıfır kaldı. Bu yüzden motosiklet için varsayılan çözünürlük veya filtre değiştirilmedi. Daha yüksek çözünürlük iyileşme kanıtı değildir.

İlk kareler gözden geçirildi: ilk sahne yoğun, eğik kavşak görünümü (2688×1512); ikinci sahne küçük motorların bulunduğu tepeden kavşak görünümü (1904×1071). Bu görüntüler sabit kullanıcı kamerasının veya tüm motosiklet türlerinin başarı ölçümü değildir. Motor=10 sınıfı COCO motorcycle sınıfına eşlenir; veri kümelerinin araç türü sınırları tamamen aynı olmayabilir.

## Protokol

- Tüm GT motor=10 ve score=1 satırları, tüm boyut ve örtülmelerle puanlanır. Kare numaraları bir tabanlı kaynaktan sıfır tabanlı JSON indeksine çevrilir. x,y,w,h kutuları x1,y1,x2,y2 biçimine çevrilir.
- score=0, category=0 veya 11 bölgeleri göz ardı edilir. Tahmin alanının en az %50’si bu bölgedeyse ve herhangi geçerli GT motorla IoU>=0.5 eşleşmiyorsa tahmin puan dışıdır. Başka sınıflar motor etiketi yerine geçirilmez.
- Yerel YOLO26s ve RT-DETR-L, RTX 2050/CUDA/FP16, conf=0.01, IoU=0.5, 640 px ve aynı ByteTrack ayarı kullanır. YOLO ayrıca 1280 px karşılaştırmasında çalıştırıldı. Hız MP4 kodlaması hariçtir.
- Temel dedektör+takip ölçümüdür: uygulamanın sürücü/yolcu birleştirme veya belirsiz izleri süzme adımları uygulanmadı. Bu ölçümler son web-video filtresinin doğruluğunu kanıtlamaz.
- Resmî VisDrone MOT sıralaması motor sınıfını puanlamaz. Yayımlanmış motor kimliklerinden hesaplanan IDF1/HOTA, projeye ait ayrı tanılama sonucudur.
- Arşivin tamamı (1.602.397.759 bayt) indirilmedi; iki sekansın yaklaşık 146 MB sıkıştırılmış üyeleri HTTP aralıklarıyla okundu. Her üye CRC, kare sırası ve görüntü boyutlarıyla doğrulandı. Etiket SHA256 değerleri manifestlerde; ham etiketler/görüntüler Git dışında.

```bash
.venv/bin/python scripts/evaluate_visdrone_motor_tracking.py --sequence uav0000137_00458_v --model yolo26s
.venv/bin/python scripts/evaluate_visdrone_motor_tracking.py --sequence uav0000137_00458_v --model rtdetr-l
# Aynı komutları --sequence uav0000305_00000_v ile tekrarlayın.
# YOLO çözünürlük karşılaştırması için --imgsz 1280 ekleyin.
```
