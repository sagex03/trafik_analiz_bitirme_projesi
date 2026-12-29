# Trafik görüntülerine YOLO26s uyarlaması

Durum: 8 epoch eğitim, 22.000 görüntülük sabit test ve altı sekansın toplam 2.784 karelik takip karşılaştırması tamamlandı. Aday MIO tespitinde iyileşti; farklı kamera takiplerinde geriledi. Varsayılan uygulama modeli değiştirilmedi.

## Veri ayrımı

- Mevcut MIO-TCD değerlendirmesinin seed=20261216 ile ayrılan 22.000 görüntülük test kümesi korunur.
- Kalan havuzdan belirsiz/göz ardı nesneler içeren görüntüler çıkarılır; böylece bunlar eğitimde yanlış arka plan yapılmaz.
- Sınıflar dengeli örneklenerek 5.000 benzersiz içerik seçilir; seed=20261224 ile 4.000 eğitim ve 1.000 iç doğrulamaya ayrılır.
- Testin 22.000 dosyasında 21.579 benzersiz SHA256 vardır. Seçim sırasında 503 yinelenen aday içerik dışlandı. Seçilen 5.000 içeriğin hiçbiri testte yok; eğitim ve iç doğrulama arasında da dosya/içerik çakışması yok.
- Kaynak kamera grupları bulunmadığından yakın benzer sahne veya aynı kamera üzerinden sızıntı tamamen dışlanamaz. Bu sınırlama yeni kamera genellemesi iddiasını engeller.

| Sınıf | Eğitim kutusu | İç doğrulama kutusu |
|---|---:|---:|
| Otomobil | 9.927 | 2.399 |
| Kamyon | 2.576 | 681 |
| Otobüs | 1.198 | 319 |
| Yaya | 1.646 | 396 |
| Motosiklet | 731 | 166 |

`preparation_manifest.json` dosya listeleri, SHA256 değerleri, sınıf sayıları ve seçim kararlarını içerir. Ham görüntüler kopyalanmaz; çalışma dizinine sembolik bağ kurulur. Eğitim YOLO etiketleri COCO'nun person=0, car=2, motorcycle=3, bus=5, truck=7 kimliklerini korur; model başlığı 80 sınıf olarak kalır. Böylece mevcut uygulama/değerlendirici sınıf eşlemeleri değişmez. Veri dizini `data/training/mio_traffic` Git dışındadır.

## Eğitim ve son değerlendirme

Yerel YOLO26s ağırlıkları, RTX 2050, 640 px, batch=2, AMP, AdamW, lr0=0.0003, 8 epoch, seed=20261224, workers=0. Veri/önbellek RAM'e doldurulmaz. Küçük 32/32 görüntülük bir epoch denemesi GPU bellek/API doğrulamasını geçti; bu denemenin mAP'i başarı kanıtı değildir ve ağırlığı aday olarak kullanılmaz.

```bash
.venv/bin/python scripts/prepare_mio_tcd_finetune.py
.venv/bin/python scripts/train_traffic_detector.py --smoke
.venv/bin/python scripts/train_traffic_detector.py --epochs 8
# Yalnız tam eğitim başarıyla bittikten sonra:
.venv/bin/python scripts/evaluate_adapted_traffic_detector.py
```

Eğitim başlatıcısı aynı çalışma klasörü varsa otomatik yeniden başlamayı reddeder. Canlı işlem varken tekrar başlatılmaz. `best.pt` yalnız 1.000 görüntülük iç doğrulama ile seçilir. Eski 22.000 test görüntüsü ara checkpoint veya eşik seçmek için kullanılmaz; bitiş kaydı olmadan test değerlendiricisi çalışmaz. Tam test ve bağımsız trafik takibi karşılaştırmaları başarılı olmadan uygulama modeli değiştirilmez.


## Tamamlanan deney sonucu

| Model | Sabit MIO test mAP@50 |
|---|---:|
| Önceden eğitilmiş YOLO26s | 0,3327 |
| RT-DETR-L | 0,4934 |
| MIO'ya uyarlanmış YOLO26s | 0,7773 |

Uyarlanmış modelin 22.000 görüntüde çıkarımı 260,08 sn / 84,59 görüntü-sn. Beş sınıfın tümünde AP arttı: otomobil 0,552→0,902; otobüs 0,511→0,928; yaya 0,185→0,544; motosiklet 0,126→0,749; kamyon 0,290→0,764. Bu, kamera grubu bilinmeyen MIO görüntü ayrımının sonucudur; genel kamera başarısı değildir.

| Takip sahnesi | Temel YOLO IDF1/HOTA | Uyarlanmış IDF1/HOTA |
|---|---:|---:|
| MOT17 MOT17-02-FRCNN | 0.3381/0.2922 | 0.1364/0.1186 |
| MOT17 MOT17-04-FRCNN | 0.4075/0.3652 | 0.3866/0.3342 |
| KITTI 0001 | 0.0714/0.0697 | 0.0000/0.0050 |
| KITTI 0006 | 0.3109/0.2446 | 0.1351/0.1115 |
| VisDrone uav0000137_00458_v | 0.2001/0.1527 | 0.1367/0.1173 |
| VisDrone uav0000305_00000_v | 0.0000/0.0000 | 0.0000/0.0000 |

MIO kazanımı diğer kameralara taşınmadı: altı sekansın beşinde IDF1/HOTA geriledi, birinde sıfır kaldı. Bu nedenle aday genel model olarak kabul edilmedi. Takip ölçümleri temel dedektör+ByteTrack hattıdır; uygulamanın ek filtreleri veya risk doğruluğunu kapsamaz. Makine çıktıları `adapted_model_comparison.json`, `adapted_tracking_comparison.json`; sınıf ve kaynak kapsamı ilgili veri kümesi raporlarındadır. Yeni bir aday için önce kamera çeşitliliğini koruyan eğitim karışımı ve ayrı iç doğrulama tasarlanmalıdır. Bu testlerde ağırlık veya eşik seçimi yapılmadı.
