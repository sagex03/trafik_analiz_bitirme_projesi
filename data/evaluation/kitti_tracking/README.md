# KITTI kamyon takip tanılaması

Kaynak: [KITTI resmî tracking sayfası](https://www.cvlibs.net/datasets/kitti/eval_tracking.php). Resmî eğitim bölümünden `0001` ve `0006`: toplam **717 kare, 4 kamyon izi, 178 kamyon kutusu**. Görüntüler hareketli araç kamerasından gelir; sabit trafik kamerası genellemesi değildir. Resmî KITTI leaderboard car/person değerlendirdiği için buradaki Truck ölçümü projeye ait ayrı protokoldür.

| Sekans | Model | Kare | GT iz/kutu | IDF1 | HOTA | IDFP | IDFN | Model takip kare/sn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0001 | yolo26s | 447 | 2/77 | 0.0714 | 0.0697 | 58 | 72 | 86.52 |
| 0001 | rtdetr-l | 447 | 2/77 | 0.2662 | 0.2817 | 177 | 38 | 27.49 |
| 0006 | yolo26s | 270 | 2/101 | 0.3109 | 0.2446 | 62 | 71 | 70.46 |
| 0006 | rtdetr-l | 270 | 2/101 | 0.3608 | 0.2978 | 158 | 44 | 25.45 |

RT-DETR her iki sekansta daha yüksek IDF1/HOTA verdi; skorlar yine de düşük ve yanlış/kaçırılan izler yüksek. Eşik seçimi bu sekanslardan yapılmadı; bu veriyle sınıfa özel bir ayar iyileştirmesi kanıtlanmış değildir. Uygulama varsayılan modeli değiştirilmedi.

## Protokol ve yeniden üretim

- İki model aynı 717 kareyi sıralı olarak RTX 2050/CUDA, 640 px, FP16, conf=0.01, IoU=0.5 ve proje ByteTrack ayarıyla işledi. Sadece `truck` tahminleri ölçülür; uygulamanın ek gösterim/sınıf/rider filtrelerini ve video kodlamasını kapsamaz.
- Tüm Truck etiketleri, örtülmüş/kırpılmış olanlar dahil, yükseklik eşiği uygulanmadan puanlanır. DontCare bölgesinde kutu alanının en az yarısı kalan tahminler, gerçek bir kamyon etiketiyle IoU>=0.5 eşleşmesi yoksa dışlanır. Diğer sınıflar değerlendirme dışında kalır.
- Takip IDF1 değerlendirmesinde IoU=0.5; HOTA 0.05–0.95 eşikleri kullanılır. Kareleri ve GT kutularını tahminlerle birebir eşleştiren denetimler geçti. Hız yalnız model takip hattını içerir.
- Resmî etiket ZIP SHA256 değeri her manifestte yer alır. 15.813.146.295 bayt görsel arşivin tamamı indirilmedi; yalnız seçili sekanslar HTTP aralıklarıyla alındı. Dört bağlantıyla küçük gruplar halinde aktarıldı; ZIP CRC, kare sırası, görüntü açılması ve boyutları denetlendi. Görüntüler Git dışında tutulur.

```bash
.venv/bin/python scripts/evaluate_kitti_truck_tracking.py --sequence 0001 --model yolo26s
.venv/bin/python scripts/evaluate_kitti_truck_tracking.py --sequence 0001 --model rtdetr-l
# Aynı komutları --sequence 0006 ile tekrarlayın.
```

Tam tahmin, yer-gerçeği, metrik ve çalıştırma özetleri sekans klasörlerindedir. İki kamera/yalnız dört kamyon izi ve yüksek örtülme nedeniyle geniş kamyon başarısı kanıtı olarak kullanılamaz. Motosiklet sınıfı bu protokole dahil değildir.
