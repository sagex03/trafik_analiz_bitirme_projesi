# COCO val2017 model karşılaştırma altkümesi

Bu altküme YOLO26s ve RT-DETR-L dedektörlerini **aynı görüntüler, etiketler, çözünürlük ve sınıflarla** karşılaştırmak için hazırlanır. COCO val2017, COCO train2017'den ayrı tutulan resmî doğrulama bölümüdür. COCO128 kullanılmıyor: Ultralytics belgesine göre COCO128 ilk 128 train2017 görüntüsüdür ve aynı görüntüler eğitim/doğrulamada kullanılır; COCO üzerinde önceden eğitilmiş ağırlıklarda bu, bağımsız performans ölçümü vermez.

## Örnekleme ve kapsam

- Seed 2026 ile proje sınıflarının her birinde (`person`, `car`, `motorcycle`, `bus`, `truck`) 25'er pozitif görüntü seçilir; sınıf grupları örtüşebildiği için görüntüler tekilleştirilir.
- Bu beş sınıfı içermeyen 20 görüntü de örnekleme eklenir; böylece sınıf dışı yanlış pozitifler ölçümde görülebilir.
- Varsayılan örnek toplam 142 görüntüdür. Her seçilen görüntünün COCO YOLO etiket dosyası korunur; değerlendirme yalnızca proje sınıf kimliklerini `0, 2, 3, 5, 7` ölçer.
- Bu, sınıf-pozitif görüntülere göre tabakalı bir genel COCO altkümesidir. Trafik kamerası dağılımını temsil etmez; sonuçlar trafik videosundaki mAP olarak sunulamaz. `person` sınıfı yalnızca yaya anlamına gelmez ve COCO motosiklet sürücüsünü ayrıca kişi olarak etiketleyebilir. Video alanına özgü nihai mAP için yerel videolardan eksiksiz elle etiketlenmiş bir küme ayrıca gereklidir.

## Hazırlama ve ölçme

142 görüntü, COCO etiketleri ve `manifest.json` hazır. Resmî görsel sunucusundaki HTTPS sertifikası bu çalışma ortamında doğrulanmadı. Sertifika kontrolünü kapatmak yerine Hugging Face üzerinde sabitlenmiş COCO aynasının HTTPS `Range` istekleri kullanıldı; arşivin tamamı yerine seçilen JPEG'ler alındı. TLS doğrulaması açık tutuldu ve `zipfile` her JPEG'in CRC bütünlüğünü denetledi. Hiçbir Python paketi kurulmadı.

GPU'da aynı veri ve ayarlarla alınan sonuç:

| Model | mAP@50 | mAP@50:95 | Precision | Recall | GPU çıkarım hızı* |
|---|---:|---:|---:|---:|---:|
| YOLO26s | 0,721 | 0,540 | 0,791 | 0,624 | 84,15 kare/sn |
| RT-DETR-L | **0,748** | **0,563** | 0,753 | **0,668** | 17,32 kare/sn |

*RTX 2050, 640 piksel girdi ve batch=4; yalnızca model çıkarım bileşenidir, web uygulamasının video baştan sona FPS'i değildir. Test kümesi sınıf-pozitif karelere göre seçilmiş küçük bir COCO altkümesidir. COCO `person` sınıfı yaya ile aynı kapsam değildir; bu değerler trafik kamerası alan başarısı olarak yorumlanmamalıdır. Trafik videosu için aynı şekilde tüm hedef sınıfları kapsayan elle kontrol edilmiş yerel etiketli kareler hâlâ gereklidir.

Model ağırlıkları proje klasöründe zaten bulunmalıdır. Veri klasörünü baştan oluşturmak gerekirse:

```bash
.venv/bin/python scripts/prepare_coco_val_subset.py
```

Ardından iki modeli aynı GPU ve `imgsz=640`, `IoU=0.50` ayarlarıyla değerlendirin:

```bash
.venv/bin/python scripts/evaluate_coco_val_subset.py
```

Karşılaştırma `model_comparison.json` dosyasına yazılır. İndirilen görseller `.gitignore` ile Git dışında tutulur; küçük etiketler, manifest ve ölçüm raporu proje klasöründe kalır. Dataset lisans metni `LICENSE` dosyasına çıkarılır. Ultralytics COCO/COCO128 veri dokümanları: [COCO](https://docs.ultralytics.com/datasets/detect/coco), [COCO128](https://docs.ultralytics.com/datasets/detect/coco128). Kullanılan sabitlenmiş arşiv aynası: [COCO val2017 mirror](https://huggingface.co/datasets/pcuenq/coco-2017-mirror/tree/fbbee70f52f540987cca6936c9f1d7b1ff969ad1).
