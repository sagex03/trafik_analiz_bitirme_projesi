# MOT17 yaya takip karşılaştırması

Kaynak: [MOTChallenge resmî MOT17 sayfası](https://motchallenge.net/data/MOT17/). Bu sonuçlar MOT17'nin yaya sınıfını ölçer; araç, motosiklet veya trafik kamerasına özgü başarı kanıtı değildir. Veri lisansı CC BY-NC-SA 3.0'dır.

İki resmî eğitim sekansı sırayla 640 ve 1280 giriş boyutlarında YOLO26s+ByteTrack ile RTX 2050/CUDA üzerinde değerlendirildi. 640 geçişi projenin varsayılan model ayarıdır. 1280 geçişinde aynı kareler ve etiketler kullanıldı; 1280 değeri Streamlit uygulamasında isteğe bağlı ve varsayılanı kapalı yalnız-yaya ikinci geçişe temel olur.

| Sekans | Kare | GT izi | GT kutusu | Giriş | IDF1 | HOTA | IDFP | Hız (kare/sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02-FRCNN | 600 | 62 | 18.581 | 640 | 0,3381 | 0,2922 | 1.708 | 86,37 |
| MOT17-02-FRCNN | 600 | 62 | 18.581 | 1280 | 0,3934 | 0,3278 | 2.906 | 37,29 |
| MOT17-04-FRCNN | 1.050 | 83 | 47.557 | 640 | 0,4075 | 0,3652 | 3.952 | 80,22 |
| MOT17-04-FRCNN | 1.050 | 83 | 47.557 | 1280 | 0,5556 | 0,4789 | 9.480 | 36,41 |

1280 çözünürlükte her iki sekansın IDF1/HOTA değeri arttı; yanlış pozitif iz sayısı da yükseldi ve ölçülen takip hızı yaklaşık yarıya indi. Bu nedenle uygulamada yüksek çözünürlükte tüm sınıfları tekrar çalıştırmak yerine yalnız yaya geçişi sunulur; sonuç kullanıcı videosunda gözle kontrol edilmelidir ve varsayılan 640 ayarı değişmedi.

Etiket ve tahmin JSON'ları sekans dizinlerindedir. Görüntü kareleri çalışma sırasında hazırlandı ancak `.gitignore` kapsamındadır. Resmî 5,5 GB MOT17 görüntü ZIP'inin tamamı indirilmedi; betik yalnızca ilgili sekans üyelerini HTTP aralıklarıyla okudu. Yeniden üretim: `scripts/prepare_mot17_pedestrian_tracking.py --sequence MOT17-02-FRCNN --imgsz 640` (sekans ve çözünürlük seçenekleri betiğin yardımında açıklanır).
