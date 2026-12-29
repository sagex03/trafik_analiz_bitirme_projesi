# UA-DETRAC çok izli takip ölçümü

## Kapsam

- Kaynak: [UA-DETRAC resmî veri sayfası](https://sites.google.com/view/daweidu/projects/ua-detrac), ayrık **test** XML anotasyonları.
- Kamera sekansı: `MVI_39501`; 960×540 çözünürlükte 540/540 ardışık kare.
- COCO hedef sınıf eşlemesi: UA-DETRAC `car` + `van` → `car`; `bus` → `bus`. `others` ve resmî `ignored_region` içindeki tahmin merkezleri skordan çıkarılır.
- Gerçek etiket: 4.160 otomobil/van kutusu ve 1.618 otobüs kutusu; 23 otomobil/van ve 5 otobüs izi.
- Model: YOLO26s + ByteTrack; RTX 2050, CUDA, FP16/640 px. GPU çıkarım/takip süresi 6,644 sn, 81,281 kare/sn. Video kodlama bu hız ölçümüne dahil değildir.

## Sonuç

| Sınıf | IDF1 | HOTA | IDTP | IDFP | IDFN |
|---|---:|---:|---:|---:|---:|
| Otomobil + van | 0,6146 | 0,4203 | 2.267 | 950 | 1.893 |
| Otobüs | 0,7809 | 0,6285 | 1.171 | 210 | 447 |
| Overall IDF1 / sınıf ortalaması HOTA | **0,6627** | **0,5244** | 3.438 | 1.160 | 2.340 |

IDF1, IoU≥0,50 eşleşmelerinin global iz-ID atamasıyla; HOTA, TrackEval referansındaki global hizalamayla 0,05–0,95 IoU eşiklerinin ortalaması olarak hesaplanır. Bu sonuç iki sınıf, tek kamera sekansı ve YOLO26s içindir; yaya, motosiklet, kamyon, başka kamera veya RT-DETR-L sonucunu temsil etmez.

## Yeniden üretme

Resmî `DETRAC-Test-Annotations-XML.zip` dosyasını UA-DETRAC sayfasındaki anotasyon klasöründen `data/raw/ua_detrac/` içine koyun. Betik seçilen sekansın resimlerini 9,2 GB arşivden HTTP byte-range istekleriyle alır; tam görsel arşivini indirmez.

```bash
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_39501 --prepare-only
.venv/bin/python scripts/prepare_ua_detrac_tracking.py --sequence MVI_39501
.venv/bin/python scripts/evaluate_tracking_sample.py \
  --ground-truth data/evaluation/ua_detrac_test/MVI_39501/ground_truth.json \
  --predictions data/evaluation/ua_detrac_test/MVI_39501/predictions_yolo26s.json \
  --output data/evaluation/ua_detrac_test/MVI_39501/tracking_metrics_yolo26s.json
```

Çalıştırma CUDA GPU yoksa CPU'ya geçmez; hata verir. Üretilen görüntüler `.gitignore` kapsamındadır; yer-gerçeği, tahmin, manifest ve metrik JSON'ları bu rapordaki ölçüm kanıtıdır.
