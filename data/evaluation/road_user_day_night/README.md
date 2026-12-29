# Yaya ve motosiklet takibi ön ölçümü

29 Aralık 2026 · YOLO26s + ByteTrack · NVIDIA GeForce RTX 2050

Gündüz klipleri MOT17-02-FRCNN (600 kare) ve VisDrone MOT doğrulama arşivindeki motosiklet sekanslarıdır. Gece klibi VisDrone MOT arşivindeki hareketli drone çekimi `uav0000117_02622_v` (349 kare) olup 89 yaya ve 7 motosiklet izi içerir. Her kayıt aynı kaynak kareleri ve veri kümesinin kendi etiketleriyle karşılaştırıldı. [MOT17](https://motchallenge.net/data/MOT17/) · [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)

## Canlı akış ayarlarıyla kayıt üzerinden ölçüm

Standart ayar 960×540 görüntü ve 640 piksel model girişi kullanır. Ayrıntılı ayar 1280×720 görüntü, 960 piksel model girişi ve Beşiktaş'ta kullanılan ByteTrack profilini birlikte dener. Test kareleri sırayla işlendi. Yayın bağlantısı, gecikmesi ve kare atlama davranışı bu ölçümün kapsamı dışında.

| Kayıt | Sınıf | Mod | Referans | Doğru | Kaçırılan | Yanlış sınıf | Eşleşmeyen kutu | ID değişimi | IDF1 | HOTA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gündüz · MOT17-02 | Yaya | [Standart](MOT17-02-FRCNN_live_standard.json) | 18581 | 5312 | 13269 | 0 | 481 | 59 | 0.3504 | 0.3052 |
| Gündüz · MOT17-02 | Yaya | [Ayrıntılı](MOT17-02-FRCNN_live_detailed.json) | 18581 | 8005 | 10575 | 1 | 864 | 120 | 0.4270 | 0.3372 |
| Gündüz · VisDrone 0137 | Motosiklet | [Standart](uav0000137_00458_v_live_standard.json) | 2970 | 352 | 2513 | 105 | 176 | 12 | 0.1658 | 0.1313 |
| Gündüz · VisDrone 0137 | Motosiklet | [Ayrıntılı](uav0000137_00458_v_live_detailed.json) | 2970 | 681 | 1728 | 561 | 603 | 34 | 0.2214 | 0.1832 |
| Gündüz · VisDrone 0305 | Motosiklet | [Standart](uav0000305_00000_v_live_standard.json) | 1066 | 0 | 1044 | 22 | 0 | 0 | 0.0000 | 0.0000 |
| Gündüz · VisDrone 0305 | Motosiklet | [Ayrıntılı](uav0000305_00000_v_live_detailed.json) | 1066 | 0 | 757 | 309 | 0 | 0 | 0.0000 | 0.0000 |
| Gece · VisDrone 0117 | Yaya | [Standart](uav0000117_02622_v_live_standard.json) | 8164 | 1307 | 6857 | 0 | 317 | 98 | 0.1567 | 0.1426 |
| Gece · VisDrone 0117 | Motosiklet | [Standart](uav0000117_02622_v_live_standard.json) | 778 | 0 | 704 | 74 | 43 | 0 | 0.0000 | 0.0000 |
| Gece · VisDrone 0117 | Yaya | [Ayrıntılı](uav0000117_02622_v_live_detailed.json) | 8164 | 3380 | 4784 | 0 | 1211 | 205 | 0.3288 | 0.2587 |
| Gece · VisDrone 0117 | Motosiklet | [Ayrıntılı](uav0000117_02622_v_live_detailed.json) | 778 | 28 | 675 | 75 | 81 | 1 | 0.0586 | 0.0349 |

## Dosya yükleme ayarlarıyla ölçüm

Standart dosya modunda 640, ayrıntılı dosya modunda 1280 piksel model girişi kullanıldı. Ayrıntılı mod ek bölgesel yaya taraması ve dosya akışının iz düzeltmelerini de içerir. Kareler arasında ByteTrack durumu korunarak dosya ölçümleri yeniden üretildi.

| Kayıt | Sınıf | Mod | Referans | Doğru | Kaçırılan | Yanlış sınıf | Eşleşmeyen kutu | ID değişimi | IDF1 | HOTA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gündüz · MOT17-02 | Yaya | [Standart](MOT17-02-FRCNN_standard.json) | 18581 | 3929 | 14647 | 5 | 426 | 53 | 0.2672 | 0.2546 |
| Gündüz · MOT17-02 | Yaya | [Ayrıntılı](MOT17-02-FRCNN_detailed.json) | 18581 | 8314 | 10240 | 27 | 1257 | 116 | 0.4378 | 0.3572 |
| Gündüz · VisDrone 0137 | Motosiklet | [Standart](uav0000137_00458_v_standard.json) | 2970 | 473 | 2493 | 4 | 1507 | 14 | 0.1547 | 0.1476 |
| Gündüz · VisDrone 0137 | Motosiklet | [Ayrıntılı](uav0000137_00458_v_detailed.json) | 2970 | 432 | 2311 | 227 | 1952 | 19 | 0.0949 | 0.1232 |
| Gece · VisDrone 0117 | Yaya | [Standart](uav0000117_02622_v_standard.json) | 8164 | 612 | 7546 | 6 | 144 | 54 | 0.0832 | 0.1011 |
| Gece · VisDrone 0117 | Motosiklet | [Standart](uav0000117_02622_v_standard.json) | 778 | 7 | 761 | 10 | 371 | 0 | 0.0121 | 0.0092 |
| Gece · VisDrone 0117 | Yaya | [Ayrıntılı](uav0000117_02622_v_detailed.json) | 8164 | 3365 | 4799 | 0 | 1898 | 206 | 0.3094 | 0.2453 |
| Gece · VisDrone 0117 | Motosiklet | [Ayrıntılı](uav0000117_02622_v_detailed.json) | 778 | 30 | 721 | 27 | 106 | 0 | 0.0656 | 0.0582 |

## Motosiklet tespitinin aşamaları

Bu tablo doğru sınıfla en az %50 kutu örtüşmesi sağlayan **referans kutularını** sayar. İlk iki sütun sürücüyle birleştirme öncesindeki kutuyu ölçer. Son sütun iz devamı ve sürücüyle birleştirme sonrasındaki uygulama kutusunu ölçer.

| Kayıt | Canlı ayar | YOLO | ByteTrack sonrası | Uygulama çıkışı | Uygulamada yaya |
|---|---|---:|---:|---:|---:|
| Gündüz · VisDrone 0137 | Standart | 923 | 316 | 352 | 105 |
| Gündüz · VisDrone 0137 | Ayrıntılı | 902 | 636 | 681 | 425 |
| Gündüz · VisDrone 0305 | Standart | 18 | 0 | 0 | 0 |
| Gündüz · VisDrone 0305 | Ayrıntılı | 1 | 0 | 0 | 153 |
| Gece · VisDrone 0117 | Standart | 11 | 0 | 0 | 74 |
| Gece · VisDrone 0117 | Ayrıntılı | 33 | 19 | 28 | 75 |

## Öne çıkan bulgular

- Canlı ayrıntılı ayarda MOT17 gündüz yayalarında 5.312 yerine 8.005 kutu doğru eşleşti. VisDrone gece yayalarında doğru eşleşme 1.307'den 3.380'e yükseldi. Aynı gece kaydında eşleşmeyen yaya kutusu 317'den 1.211'e, kimlik değişimi 98'den 205'e çıktı.
- Ayrıntılı gece ayarında YOLO'nun 33 doğru motosiklet kutusundan ByteTrack çıkışında 19 eşleşme kaldı. Uygulama çıkışında 28 eşleşmenin 9'u iz devamıyla üretildi. Yedi referans motosikletten ikisi en az bir karede doğru eşleşti. 75 referans kutusu yaya etiketiyle eşleşti.
- Birinci gündüz motosiklet kaydında ayrıntılı ayar 352 yerine 681 doğru kutu buldu. Yanlış sınıf da 105'ten 561'e çıktı. Bu kayıtta ham YOLO eşleşmeleri 923 ve 902 iken ByteTrack sonrası 316 ve 636 oldu. İkinci, daha dik açılı gündüz çekiminde iki modda da 1.066 referans motosiklet kutusuyla doğru eşleşme kurulamadı.

## Sonuçların kapsamı

- Her karede önce doğru sınıf ve en az %50 kutu örtüşmesiyle (IoU ≥ 0,50) bire bir eşleşme kuruldu. Kalan kutulardan başka bir sınıfla eşleşenler yanlış sınıf, eşleşme bulunmayan referanslar kaçırılan olarak sayıldı. Eşleşmeyen tahmin kutuları kendi sınıfında ayrıca sayıldı. Veri kümesinin göz ardı edilecek alanları uygulandı. Bu sayılar benzersiz araç sayısı yerine karelerdeki kutuları ifade eder.
- ID değişimi, aynı referans nesnesinin doğru eşleştiği ardışık gözlemlerde görülen kimlik farkıdır. IDF1 ve HOTA ayrıca hesaplandı. Canlı örnekler ağ aktarımı olmadan işlendiği için rapor canlı yayın FPS'i vermez. Bir modun daha çok kutu bulmasıyla mutlak ID değişimi sayısı da artabilir.
- YOLO ve uygulamanın motosiklet kutusu sürücü birleştirmesi nedeniyle farklı alanları kaplayabilir. Özellikle küçük kutularda konum farkı eşleşme sonucunu etkiler. Bu yüzden aşama karşılaştırması modelin hiç kutu üretmemesiyle, kutunun yanlış yerde olması veya sonradan kaybolmasını tek başına tamamen ayırmaz.
- Sabit MOBESE kameralarına genelleme için kendi kayıtlarımızdan gündüz/gece, yakında/uzakta ve örtülmüş izleri içeren daha geniş, bağımsız etiketli örnekler gerekir. Daha önceki Beşiktaş pilotunda tek gece motosikleti 36 karede incelendi. O sonuç ayrı tutuldu. [Beşiktaş pilotu](../besiktas_live_motorcycle_check.json)
- Çalışma bir ölçümdür. Uygulama ayarları ve ağırlıklar ölçüm boyunca sabit tutuldu.

## Yeniden çalıştırma

Aşağıdaki örnekte resmî VisDrone2019-MOT doğrulama arşivinin yerel kopyası kullanılır. Komutlar proje kökünde, mevcut sanal ortam ve CUDA ile çalışır.

```bash
.venv/bin/python scripts/prepare_road_user_night.py /dosya/yolu/VisDrone2019-MOT-val.zip
.venv/bin/python scripts/audit_road_user_tracking.py \
  data/evaluation/road_user_day_night/uav0000117_02622_v \
  --illumination night --mode live_detailed --audit-stages \
  --output data/evaluation/road_user_day_night/uav0000117_02622_v_live_detailed.json
```
