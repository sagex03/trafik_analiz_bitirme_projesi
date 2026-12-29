# Uygulama filtrelerinin gerçek takip verisindeki etkisi

25 Aralık 2026. Mevcut YOLO26s, 640 px, ByteTrack ve RTX 2050 ile dört yerel sekansın toplam 2.839 karesi yeniden işlendi; yeni paket, veri veya ağırlık indirilmedi. Tüm beş sınıf ve güven puanları kaydedildi. MOT17-02/04 için 600/1.050 karenin resmî yaya etiketleri, kullanıcı videolarında yalnız 9/8 yaklaşık motosiklet etiketi puanlanır. Kullanıcı anotasyonları bağımsız ikinci kişi tarafından doğrulanmadı.

Önce/sonra aynı kaydedilmiş tahminlerde hesaplanır. Eski yalnız-yaya MOT17 çıkarımlarıyla veya başka tarihteki kullanıcı-video skorlarıyla doğrudan önce/sonra kıyası yapılmaz. MOT17 ignore bölgeleri mevcut tanılama protokolündeki IoA>=0,5 kuralıyla iki aşamaya aynı uygulanır. Resmî leaderboard sonucu değildir.

| Sekans | Önce IDF1 | Sonra IDF1 | Önce HOTA | Sonra HOTA |
|---|---:|---:|---:|---:|
| MOT17-02 | 0,2545 | 0,2611 | 0,2498 | 0,2528 |
| MOT17-04 | 0,3440 | 0,3439 | 0,3144 | 0,3144 |
| traffic_video3, seçilmiş 9 kare | 0,8421 | 0,8421 | 0,6173 | 0,6173 |
| traffic_video4, seçilmiş 8 kare | 0,6667 | 0,6667 | 0,4430 | 0,4430 |

Küçük yaya kutusunun güvenilirliğinde yalnız küçüldüğü bölüm yerine tüm aynı yaya izinin güven kanıtı kullanılır. Mevcut 3 gözlem/ortalama 0,50 ve kutu güven eşikleri değiştirilmedi. İki MOT17 sahnesinde toplam 86 ek doğru kare eşleşmesi, 21 ek yanlış kimlik eşleşmesi vardır. İkinci sahnede IDF1 çok az geriler; evrensel iyileşme iddiası yoktur. Filtreli sonucun ham takipten düşük kalması ve dedektörün kaçırmaları hâlâ açık sorundur.

Motosiklet izini gözlendiği süreden fazla uzatmama denemesi ilk yaya sahnesini iyileştirdi fakat kullanıcı scooter kesitinde bir doğru eşleşmeyi kaybettirdi. Dağıtıma alınmadı; trial_limited_motor adlı ayrı JSON dosyaları denemeyi saklar. Motosiklet eşleştirme süresi eski davranışta bırakıldı.

`baseline_filters.json` eski iki işlevi içerir. Kaynak geri oluşturulup SHA256'sı ilk MOT17 yakalamasındaki tam app.py özetiyle birebir doğrulandı: 2f35152a97ecc0284f76933d5110b0490b355c701720918752b3013cfcbef951. `comparison.json` kapsamı, kare sayısını, donanımı, önce/sonra ve arayüz doğrulamasını içerir. Ayrıntılı tahmin/metrikler her sekans dizinindeki app_filter_* dosyalarındadır.

Tekrar ölçmek için proje kökünde, mevcut yakalama üzerinden:

```bash
.venv/bin/python scripts/evaluate_app_filter_tracking.py --sequence MOT17-02-FRCNN --phase evaluate --variant legacy
.venv/bin/python scripts/evaluate_app_filter_tracking.py --sequence MOT17-02-FRCNN --phase evaluate --variant revised
```

Diğer izin verilen sekans adları MOT17-04-FRCNN, traffic_video3_tracking, traffic_video4_tracking. Capture aşaması yalnız CUDA ve eksiksiz yerel görüntülerle çalışır; mevcut app_filter_capture.json varsa çıkarımı tekrar başlatmaz.
