# İki UA-DETRAC test sahnesinde takip

## Ölçüm kapsamı

Resmî UA-DETRAC test anotasyonlarından iki farklı görünüm birleştirildi: `MVI_39501` (gündüz yoğun arter, 540 kare) ve `MVI_40774` (gece kavşağı, 950 kare). Toplam **1.490/1.490 kare**, 44 yer-gerçeği izi ve 11.405 hedef kutusu ölçüme girdi. Her sahne için tüm ardışık kareler kullanıldı.

Sınıflar: UA-DETRAC `car` + `van` → `car` (otomobil/van), `bus` → `bus`. `others` ve resmî `ignored_region` içindeki tahmin merkezleri skor dışında tutuldu. Yaya, motosiklet ve kamyon UA-DETRAC anotasyonlarında yer almadığından bu raporda ölçülmez.

## Birleşik sonuç

YOLO26s + ByteTrack, RTX 2050 CUDA FP16/640 px:

| Kapsam | Kare | İz | GT kutusu | IDF1 | HOTA |
|---|---:|---:|---:|---:|---:|
| Otomobil + van | 1.490 | 38 | 9.027 | 0,7877 | 0,6545 |
| Otobüs | 1.490 | 6 | 2.378 | 0,8536 | 0,7281 |
| Birleşik | **1.490** | **44** | **11.405** | **0,8016** | **0,6913** |

Birleşik IDF1 sınıf kutu sayılarına göre mikro, HOTA sınıf ortalamasıdır. Her iki sekansın kare indeksi birleştirilirken hem yer-gerçeği hem tahmin iz kimliklerine kaynak sekans öneki eklendi; iki kameradaki aynı sayısal ID yanlışlıkla aynı nesne kabul edilmez.

| Sekans | Kare | IDF1 | HOTA | Model takip süresi | Model kare/sn |
|---|---:|---:|---:|---:|---:|
| MVI_39501 | 540 | 0,6627 | 0,5244 | 6,644 sn | 81,281 |
| MVI_40774 | 950 | 0,9327 | 0,8700 | 9,381 sn | 101,273 |

FPS, dedektör+ByteTrack çıkarımını kapsar; MP4 kodlama ve Streamlit/HTTP işleri dahil değildir. Metrikler [TrackEval referanslı değerlendirici](../../../scripts/evaluate_tracking_sample.py) ile hesaplanır.

## Yeniden üretme

İki sahnenin anotasyonları, tahminleri ve manifestleri `../MVI_39501/` ile `../MVI_40774/` altındadır. Görsel kareleri 9,2 GB arşivin tamamını indirmeden hazırlayın, RTX GPU ile takip edin ve birleştirin:

```bash
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_39501 --prepare-only
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_39501
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_40774 --prepare-only
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_40774
.venv/bin/python scripts/combine_tracking_sequences.py
.venv/bin/python scripts/evaluate_tracking_sample.py \
  --ground-truth data/evaluation/ua_detrac_test/combined/ground_truth.json \
  --predictions data/evaluation/ua_detrac_test/combined/predictions_yolo26s.json \
  --output data/evaluation/ua_detrac_test/combined/tracking_metrics_yolo26s.json
```

Tek sekans betiği CUDA GPU yoksa durur; CPU kullanımına düşmez. Kareler `.gitignore` kapsamındadır. Bu iki sahne daha güçlü çok-sınıflı takip kanıtı sağlar, ancak beş proje sınıfının tamamını veya riskli olay doğruluğunu kapatmaz.
