# IDF1 takip pilotu

Bu klasör, uygulamanın takip kimliklerini etiketli gerçek karelerle ölçmek için kullanılır. IDF1, aynı gerçek nesneye videodaki kareler boyunca doğru ve tutarlı takip kimliği verilmesini değerlendirir.

`frames/images/` altında kısa örnek videonun 0–8. saniyelerinden yarım saniye aralıkla çıkarılmış 17 kare bulunur. İlk anotasyon pilotu `ground_truth.json` içindedir: 4–8. saniyelerde görülen motosiklet ve üzerindeki kişiler dokuz karede (4–8 saniye arası yarım saniye aralıklarla) `moto_A` kimliğiyle elle etiketlenmiştir. Kareler arasında bu nesne bir miktar kapanır ve diğer araçlara çok yakındır; kutular yaklaşık elle çizilmiştir. Bu nedenle pilot sonuç çıkarsa bile yalnızca bu dokuz kareye özgü bir ön kontroldür. Başka bir değerlendirici kutuları gözden geçirip düzeltmeden bunu nihai akademik metrik olarak kullanmayın.

## Adımlar

1. Uygulamada **Önceki örnek: kavşak (8 sn)** videosunu analiz edin.
2. Sonuç bölümündeki **IDF1 için takip tahminlerini indir (JSON)** düğmesine basın. Örnek uygulama çalıştırmalarında YOLO26s tahminleri `predictions.json`, RT-DETR-L tahminleri `predictions_rtdetr-l.json` dosyasına ayrı kaydedilir.
3. Bu videoda seçtiğiniz karelerdeki her motosikletin kutusunu aynı `track_id` ile elle etiketleyin. Aynı gerçek motosiklete sonraki karede farklı ID vermeyin. Bu pilot yalnızca `motorcycle` sınıfını ölçer; diğer sınıflar bu ölçümün kapsamı dışındadır.
4. Aşağıdaki yapıyı `ground_truth.json` olarak kaydedin. `bbox_xyxy`, özgün 1280×720 görüntüde `[sol, üst, sağ, alt]` piksel koordinatlarıdır. Videodaki motosiklet ile sürücü/yolcu tek bir motosiklet kutusu sayılır.
5. Terminali proje klasöründe açıp şu komutu çalıştırın:

```bash
.venv/bin/python scripts/evaluate_tracking_sample.py \
  --ground-truth data/evaluation/traffic_video3_tracking/ground_truth.json \
  --predictions data/evaluation/traffic_video3_tracking/predictions.json \
  --iou 0.5 \
  --output data/evaluation/traffic_video3_tracking/idf1_result.json
```

## Mevcut pilot sonucu

`idf1_result.json`, 120, 135, 150, 165, 180, 195, 210, 225 ve 240 numaralı karelerdeki motosiklet izini değerlendirir. IoU eşiği 0,50 iken 9 yer-gerçeği nesnesi ve 9 tahmin eşleşmiştir: IDTP=9, IDFP=0, IDFN=0, IDF1=1,00. 135. kare, aynı motosiklet üzerinde ikinci kısa ve iç içe moto ID’sinin oluştuğu sorunu özellikle kapsar; son uygulama çalıştırmasında bu kısa tekrar izi bastırılmıştır. İncelenen karelerde aynı takip ID’si korunmuştur. Örnek tek motosiklet ve tek sahneyle sınırlı ve seçilmiştir; bu sonuç tüm videodaki ID başarısını, diğer sınıfları veya farklı videolara genellemeyi göstermez. ID birleştirme kuralı bu izdeki kısa kopmayı giderdiği için sonuç bağımsız/temsil edici doğrulama sayılmaz.

Aynı JSON HOTA, DetA ve AssA'yı 0,05–0,95 IoU eşiklerinde içerir. Değerlendirici, resmî TrackEval referansındaki küresel iz hizalamasını uygular. Bu seçilmiş dokuz karede YOLO26s HOTA=0,7573, RT-DETR-L HOTA=0,3179 verdi. IDF1 için resmî Identity yaklaşımındaki eşik üstü kare/iz eşleşmeleri önce sayılır, ardından global ID ataması yapılır; RT-DETR-L IDF1 bu nedenle 0,4615'tir. Kutular yaklaşık çizildiği ve küme tek iz/tek sınıf olduğu için bunlar yalnızca pilot ölçülerdir; tam video veya proje geneli HOTA değildir.

### Aynı seçilmiş karelerde model karşılaştırması

| Model | Etiketli motosiklet nesnesi | Tahmin nesnesi | IDTP | IDFP | IDFN | IDF1 |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s | 9 | 9 | 9 | 0 | 0 | **1,0000** |
| RT-DETR-L | 9 | 17 | 6 | 11 | 3 | **0,4615** |

İki model de aynı 8 saniyelik gerçek trafik örneğinin 251 karesini Streamlit analiz hattında RTX 2050 ile işledi. YOLO26s tam hat hızı 20,79 kare/sn (12,07 sn), RT-DETR-L 4,87 kare/sn (51,56 sn) oldu. RT-DETR-L'in seçilmiş 9 motosiklet karesinde fazla tahmin üretmesi kutuları ve izleri kare kare görsel incelemeyi gerektiriyor. Örnek yalnızca bir motosiklet/tek sahne ve seçilmiş karelerden oluştuğu için model geneli başarı sıralaması değildir. Makine sonuçları `idf1_result.json` ve `idf1_rtdetr-l_result.json` içindedir.

## Yer-gerçeği biçimi

Her etiketlenen kare, o karedeki **bütün** motosiklet izlerini içermelidir. Motosiklet yoksa `objects` boş liste olmalıdır. Kare indeksleri videonun başlangıcından itibaren sıfır tabanlıdır.

```json
{
  "video": "traffic_video3.mp4",
  "frame_width": 1280,
  "frame_height": 720,
  "evaluated_classes": ["motorcycle"],
  "frames": [
    {
      "frame_index": 120,
      "objects": [
        {
          "track_id": "moto_A",
          "class_name": "motorcycle",
          "bbox_xyxy": [1000, 150, 1210, 260]
        }
      ]
    }
  ]
}
```

Koordinatlar yukarıdaki örnekte yalnızca biçimi göstermek içindir; gerçek etiket yerine kullanılmamalıdır. IDF1/HOTA sonucu yalnızca seçilen kareler, sınıflar ve bu videodaki sahne için geçerlidir. Bu nedenle henüz tam veri kümesi başarısı değildir.
