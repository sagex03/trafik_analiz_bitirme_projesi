# Roundabout-TAU risk ölçümü — ilk baseline

İlk test baseline'ı: 2026-12-05 · Train kalibrasyonu ve süreklilik deneyi: 2026-12-08

## Kapsam ve yöntem

- Resmî test bölümündeki 19 yakın çarpışma/çarpışma klibi (C) ve 8 normal klip (A) kullanıldı.
- Mevcut `yolo26s.pt`, ByteTrack ayarı ve uygulamanın kişi/motosiklet sonrası filtreleri kullanıldı; çalışma RTX 2050 üzerinde tamamlandı.
- Her 5. kare işlendi (toplam 5.049 örnek kare); yaklaşma hızı kaynak FPS / 5 ile hesaplandı. Bu, uygulamanın tam kare video akışıyla aynı çalışma ayarı değildir.
- C klibi, risk adayı etiketli olay zaman penceresine düştüğünde pozitif sayıldı. A klibi, herhangi bir risk adayı ürettiğinde yanlış alarm sayıldı. Sonuçlar klip/olay penceresi düzeyindedir; nesne çifti için yer-gerçeği anotasyonu olmadığından araç çifti risk precision/recall/F1'i değildir.

## Eşik karşılaştırması

Bu tablo 2026-12-05'teki ilk, süreklilik filtresi eklenmemiş baseline'dır. Güncel ölçüm ve arayüz eşiği aşağıdaki süreklilik deneyi bölümünde verilmiştir.

| Risk eşiği | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 35 | 11 | 4 | 8 | 4 | %73,3 | %57,9 | %64,7 |
| 45 | 10 | 4 | 9 | 4 | %71,4 | %52,6 | %60,6 |
| **60 (uygulama varsayılanı)** | 3 | 2 | 16 | 6 | %60,0 | %15,8 | %25,0 |
| 70 | 1 | 0 | 18 | 8 | %100 | %5,3 | %10,0 |

Bu tarama, aynı test kümesinde eşiğin sonuçlara etkisini gösterir; bu kümeye bakarak üretim varsayılanını değiştirmek test verisine uyum riski taşır. Eşik 35 bu deneyde en yüksek F1'i verdi, fakat normal kliplerin 4/8'inde alarm üretti. Varsayılanı değiştirmeden önce eşik yalnızca eğitim/doğrulama bölümünde seçilmeli ve resmi testte bir kez raporlanmalıdır.

## İlk train kalibrasyonu (süreklilik filtresi öncesi)

Veri kümesinde ayrı validation bölümü olmadığı için resmi train bölümünden sabit seed ile 20 C + 20 A klip seçildi. Bu 40 klipte eşik 35 en yüksek F1'i verdi: TP=10, FP=13, FN=10, TN=7; precision %43,5, recall %50,0, F1 %46,5. Eşik taraması 35 altına inmediği için sonuç sınır değerindedir; 35'in gerçek optimum eşik olduğu kanıtlanmış değildir.

Train altkümesinde seçilen 35 eşiği, önceden üretilmiş test tahminlerine uygulandığında TP=11, FP=4, FN=8, TN=4; precision %73,3, recall %57,9, F1 %64,7 verdi. Ancak test bölümü daha önce eşik taraması için incelendi; bu yeniden puanlama train'de seçilmiş eşik kullansa da tamamen kör/bağımsız test sayılmaz. Kalibrasyon ölçümleri [`risk_calibration.json`](risk_calibration.json) içinde.

## Güncel süreklilik filtresi ve görsel hata incelemesi

Bir karede oluşan iz sıçramalarını azaltmak için adayın **0,5 saniyelik pencerede en az 3 karede** görünmesi şartı eklendi. Eşik taraması 5–100 aralığına genişletildi. Train F1'i en yüksek eşik 30 oldu: TP=8, FP=13, FN=12, TN=7; precision %38,1, recall %40,0, F1 %39,0. Testte eşik 30: TP=8, FP=2, FN=11, TN=6; precision %80, recall %42,1, F1 %55,2. Test eşik taramasında daha önce incelendiğinden bu sonucu tamamen bağımsız final ölçümü saymıyoruz.

Güncel varsayılan 60 test F1'i %26,1 (precision %75, recall %15,8) oldu; önceki tek-kare baseline F1'i %25'ti. Bu iyileşme varsayılan eşikte küçüktür. Eşik 30 train'de seçildiği için arayüzde kullanılabilir hale getirildi; fakat train F1'i %39 olduğundan otomatik raporlarda “kalibre edilmiş güvenilir eşik” gibi yorumlanmamalıdır. Değişiklik tek karelik adayları eler; genel risk kalitesi sorununu tek başına çözmez.

Hata örneklerinde `N-Gray-96TH-C2-Day-Cloudy_201-721.mp4` normal dönel kavşağında akan araçlar aday üretti. Uygulama filtrelerinden sonraki karede lamba/levha kutularının çoğu yok; görünen araçlar gerçek araçlar ve yaklaşma normal trafik akışı içinde. `N-Keystone-116TH-C2-Night_4551-4822.mp4` klibinde oto #13 ve #24 için üretilen aday, karedeki dönel kavşak hareketinin düz çizgiyle geleceğe uzatılmasına duyarlı görünüyor. Bu, kısa doğrusal TTC kestiriminin eğrisel yol üzerinde yanlış alarm üretebildiğine işaret ediyor. `Car-Rndbt-Smoky-Rangeline-2022.mp4` gece klibinde olay anında ham dedektör düşük güvenli lamba/levha kutuları da verdi; filtrelenmiş izlerde ise aday çıkmadı. Alt-orta kutu noktasıyla görüntü koordinatını değiştirme denendi, fakat test F1'i eşik 60'ta %10'a, 30'da %50'ye düştü; değişiklik geri alındı. Güncel kod kutu merkezini kullanır.

Eğrisel hareket varsayımını sınamak için sabit dönüş hızı (constant turn rate) tahmini de train ve testte karşılaştırıldı. Eşik30'da train F1'i doğrusal yöntemde %39,0, dönüş hızında %36,4; test F1'i her iki yöntemde %55,2 çıktı. Varsayılan eşik60'da test F1 doğrusal yöntemde %26,1, dönüş hızında %18,2 oldu. Bu nedenle üretim akışı doğrusal yöntemde kaldı; constant-turn modu yalnızca karşılaştırma için isteğe bağlıdır. Test bölümü geçmişte tarandığından kıyas bağımsız test sayılmaz.

## YOLO26s ve RT-DETR-L trafik akışı karşılaştırması

Aynı 20 C + 20 A train kalibrasyon klibinde, aynı ByteTrack/post-process ayarı, her 5. kare ve her modele ait en iyi train eşiği kullanıldı:

| Model | Train eşiği | Precision | Recall | F1 | Süre | Örnek kare/sn |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s | 30 | %38,1 | %40,0 | **%39,0** | 173 sn | 21,7 |
| RT-DETR-L | 80 | %31,6 | %30,0 | %30,8 | 751 sn | 5,0 |

Bu klip/olay ölçüsünde YOLO26s daha iyi F1 ve yaklaşık 4,3 kat daha yüksek örnek-kare işleme hızı verdi. RT-DETR-L eşik 60'da recall'ı %30'a çıkarsa da normal kliplerin 14/20'sinde aday üretti. Bu sonuç COCO nesne tespit mAP kıyasından farklı bir ölçüttür; model/eşik seçimi aynı train altkümesinde yapıldığı için final doğrulama değildir. RT-DETR-L test bölümünde çalıştırılmadı; train performansı YOLO26s'i geçmedi. Tam tablo [`traffic_model_comparison.json`](traffic_model_comparison.json) içinde.

## Yorum

Varsayılan 60 eşiğinde olay penceresi recall'ı düşüktür; mevcut risk puanı gerçek tehlike olaylarının çoğunu yakalayamıyor. Süreklilik şartı tek kareli gürültüyü azaltmayı hedefliyor, fakat varsayılan eşikte F1 artışı küçük kaldı. Sonraki geliştirme, görüntü koordinatlarından türetilen yakınlık ölçüsünü kamera perspektifine göre kalibre etmek ve yanlış alarm/kaçırma sahnelerini incelemektir. Test geçmişte tarandığı için performansın son teyidi yeni bir harici test örneğiyle yapılmalıdır.

Makinece okunabilir tüm klip ve aday dökümü: [`risk_evaluation.json`](risk_evaluation.json).

## Kalibrasyon dışı train doğrulaması (2026-12-08)

Resmî train split'inden, 2026 seed'li kalibrasyon grubunda yer almayan ayrı 20 C + 20 A klip seçildi. İki manifest arasında ortak klip sayısı **0**; 40 video dosyasının tamamı bulundu ve örnek video OpenCV ile açıldı. Bu, veri kümesinin yayımladığı bir validation bölümü değil; proje içinde ayrılmış train holdout'udur. Önceden kalibrasyonda seçilmiş 30 eşiğini değiştirmeden RTX 2050'de ölçtüm; her 5. kare işlendi (4.672 örnek kare, 205,69 sn).

| Değerlendirme | Eşik | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kalibrasyon train grubu | 30 | 8 | 13 | 12 | 7 | %38,1 | %40,0 | %39,0 |
| Ayrı train doğrulama grubu | **30** | 5 | 11 | 15 | 9 | %31,3 | %25,0 | %27,8 |
| Ayrı train doğrulama grubu | 60 (uygulama varsayılanı) | 4 | 2 | 16 | 18 | %66,7 | %20,0 | %30,8 |

Kalibrasyondaki eşik 30 doğrulama grubunda F1'i 39,0%'dan 27,8%'e ve recall'ı 40%'tan 25%'e düştü. Doğrulama grubunun tam eşik taramasında 55 F1=34,5% verdi; bu tarama sadece teşhis amacıyla kaydedildi, bu gruba bakarak eşik değiştirmedim. 40 kliplik grupta risk olaylarının önemli bölümü kaçırılıyor ve eşik seçimi aktarılabilir görünmüyor. Bu nedenle önceki train sonucu tek başına genellenebilir kalibrasyon sayılmamalı; uygulamadaki varsayılanı doğrulama taramasına göre ayarlamadım.

Bu ek ölçüm de klip/olay-penceresi düzeyindedir; hangi nesne çiftinin tehlikede olduğuna dair etiket içermez. Her beşinci kare örneklendiği için gerçek tam-kare web çalışmasının performans metriği değildir. Makine çıktısı: [`risk_validation.json`](risk_validation.json); ayrık örnek hazırlama manifesti `data/raw/roundabout_tau_train_validation/manifest.json`.

## Kısa klipler için uyarlamalı örnekleme doğrulaması (2026-12-08)

Hata incelemesi, 1–3 saniyelik olay kesitlerinde sabit her-5-kare örneklemesinin çok az gözlem bıraktığını gösterdi. Değerlendirme aracına süreye bağlı stride eklendi: ≤15 saniyede her kare, 15–60 saniyede her 2. kare, daha uzunda her 5. kare. Zaman hesabı `kaynak FPS / stride` ile korunuyor. Kalibrasyon ve ayrık holdout bu aynı örnekleme kuralıyla yeniden işlendi; RTX 2050 kullanıldı.

| Değerlendirme | Eşik | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uyarlamalı kalibrasyon grubu | **40** | 17 | 18 | 3 | 2 | %48,6 | %85,0 | %61,8 |
| Uyarlamalı ayrık holdout | **40** (train'de seçildi) | 13 | 17 | 7 | 3 | %43,3 | %65,0 | %52,0 |
| Uyarlamalı ayrık holdout | 30 (isteğe bağlı karar eşiği) | 15 | 17 | 5 | 3 | %46,9 | %75,0 | %57,7 |

Holdout'ta kalibrasyon eşiği 40, sabit-5 örneklemeli ilk ölçüme göre C olaylarını daha çok yakaladı; fakat normal kliplerin **17/20**'sinde aday üretildi. Uygulamanın varsayılan karar eşiği 60'tır; bu holdout'ta F1 %27,0 / recall %25,0 verdi. Karar eşiğini 30'a indirince recall %75'e çıktı, yanlış alarm sayısı aynı kaldı; bu değer yalnız teşhis içindir, arayüz varsayılanını holdout'a bakarak değiştirmedim. Kalibrasyon ve holdout performans farkı ile yüksek yanlış alarm sayısı, risk puanının güvenilir tehlike kararı vermeye hazır olmadığını gösteriyor.

Normal A sınıfından üç yüksek puanlı sahneyi (N-Gray sabah karı 2,5 sn, N-Rangeline-Elm 13,3 sn, N-Towne-Main 3,6 sn) yeniden takip edip kutularla görsel olarak inceledim. Adaylar sırasıyla iç içe bus/car kutusu, kavşak girişinde sıkışık araç dizisi ve farklı kollardan döner kavşağa yaklaşan araçlardı. Bu karelerde mevcut 2B merkez yaklaşımı, kutu örtüşmesi ve yol geometrisini yeterince ayırmıyor. Bu örnek incelemesi tek başına gerçek olay etiketi değildir; iyileştirme yönü kamera/şerit geometrisini kalibre etmek ve aynı nesneye ait iç içe izleri nesne-çifti etiketleriyle doğrulamaktır.

Bu kıyas, aynı uygulama filtresi için örnekleme duyarlılığını gösterir; halen klip/olay-penceresi ölçüsüdür ve nesne çifti yer-gerçeği değildir. Tam kare web analizinde daha sık örnekleme zaman maliyetini yükseltebilir; benchmark FPS'si tam-video uygulama FPS'si gibi yorumlanmamalı. Tam sonuçlar [`risk_calibration_adaptive.json`](risk_calibration_adaptive.json) ve [`risk_validation_adaptive.json`](risk_validation_adaptive.json) içinde. Arayüz paneli bu holdout'ta train'de seçilen 40 karar eşiğini, varsayılan 60'ı, isteğe bağlı 30'u ve önceki test raporunu ayrı satırlarda gösterir.

## Hız regresyonu alternatifi (2026-12-08)

Kareler arası tek önceki kutu farkı yerine aynı 0,1–0,6 saniyelik iz penceresindeki konumlara doğrusal regresyon uygulandı. Örnekleme yine uyarlamalıydı. Kalibrasyon grubunda en iyi eşik 45 ve F1 %60,0 oldu; önceki eşleştirme yönteminin eşik 40 sonucu F1 %61,8 idi. Train'de seçilen 45 eşiği ayrık holdout'ta TP=11, FP=13, FN=9, TN=7; precision %45,8, recall %55,0, F1 %50,0 verdi. Eşleştirme yöntemiyle train'de seçilmiş 40 eşiğinin holdout sonucu F1 %52,0 / recall %65,0 idi. Regresyon alternatifinin varsayılanı iyileştirdiğine dair kanıt yok; bu yüzden web uygulamasında kullanılmıyor. Sonuçlar [`risk_calibration_adaptive_regression.json`](risk_calibration_adaptive_regression.json) ve [`risk_validation_adaptive_regression.json`](risk_validation_adaptive_regression.json) içinde.


## Yanlış alarm kök neden denemesi (2026-12-16)

Üç yüksek puanlı normal A klibini ve üç C olay klibini aynı RTX 2050 + YOLO26s + ByteTrack hattında yeniden işledim. Normal kliplerden birinde (N-Gray, 2,5 sn, `otobüs #1 + oto #2`, risk 87, TTC 0,27 sn, aralık/kutu boyu %4) kutular iki ayrı, çok yakın takip eden aracı gösteriyor. Başka bir normal döner kavşakta (N-Illinois Zotec, 21,9 sn, `oto #4 + oto #34`, risk 68) araçlar farklı yaklaşım kollarında; düz çizgisel izdüşüm yolları kesişecekmiş gibi puanlıyor. Yağmurlu N-Springmill karesinde risk 82'lik iki otomobil adayı da normal akışta.

Kutunun dikey merkezini alt kenar/yer temas noktasına taşıyan altı kliplik teşhis denemesinde üç A klibinin üçünde de 40 puan üstü alarm sürdü; üç C olay penceresinin üçünde de aday kaldı. En yüksek normal skorlar 87→96, 82→93 ve 68→65 oldu. Bu örneklemde seçicilik artmadı; kalibrasyonsuz görüntü koordinatında taban noktası varsayılan yapılmadı.

Yalnız kaydedilmiş train/holdout adaylarıyla skor, TTC, aralık oranı ve devam-kare sayısı üzerinde geniş bir eşik ızgarası tarandı. Train'de en yüksek F1 veren kural (skor ≥45, TTC ≤1,5 sn, aralık oranı ≤%20, en az 8 kare) train F1'ini 0,618'den 0,636'ya çıkardı; aynı kural ayrık holdout F1'ini **0,520'den 0,419'a düşürdü** (TP=9, FP=14, FN=11, TN=6). Bu yüzden filtre ve taban noktası değişikliği üretim koduna alınmadı. Kök neden; sıkışık takip mesafesi, farklı kavşak kolları ve perspektifin nesne-merkezli 2B yaklaşma skorunu bozmasıdır. Kamera/şerit geometrisi ile tehlikeli/tehlikesiz nesne çifti etiketi gerekir; klip düzeyindeki normal/olay etiketleri bu hataları tek başına ayıramaz.


Grid taramasının makine çıktısı [`risk_candidate_filter_search.json`](risk_candidate_filter_search.json); aynı denemeyi `.venv/bin/python scripts/search_risk_candidate_filters.py` ile yeniden çalıştırabilirsiniz. Bu betik yalnız kayıtlı train/holdout adaylarını yeniden puanlar, modeli veya uygulama ayarlarını değiştirmez.

## Yüksek risk puanı sürekliliği (2026-12-16)

Mevcut tehlike adayı kapısı üç adet düşük risk eşiği gözlemini 0,5 saniye içinde arıyor. Bu pencerede yüksek (eşik üstü) puanın birden fazla karede sürmesini istemenin tek karelik yanlış alarmları azaltıp azaltmadığını, RTX 2050 üzerinde aynı 20 C + 20 A train klibinde taradım. Değerlendirme pencereleri ve mevcut aday kapısı değişmedi.

| En az yüksek puanlı gözlem | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (mevcut kural) | 17 | 18 | 3 | 2 | %48,6 | %85,0 | **%61,8** |
| 2 | 15 | 17 | 5 | 3 | %46,9 | %75,0 | %57,7 |
| 3 | 13 | 15 | 7 | 5 | %46,4 | %65,0 | %54,2 |
| 4 | 9 | 10 | 11 | 10 | %47,4 | %45,0 | %46,2 |
| 5 | 6 | 8 | 14 | 12 | %42,9 | %30,0 | %35,3 |

Eşik 40 ve tek yüksek gözlem, mevcut train ayarını tekrar verdi; ek süreklilik koşulu F1'i düşürdü. Bu nedenle alarm gecikmesi/ek koşul eklemedim. Bu skorlar klip/olay penceresi düzeyindedir, nesne-çifti olay etiketlemesi değildir; uygulamanın tehlikeli yakınlaşma başarım ölçütünü kapatmıyor. Tüm eşik ve klip sonuçları [`risk_score_persistence_train.json`](risk_score_persistence_train.json) içinde; yeniden üretim komutu `.venv/bin/python scripts/evaluate_risk_score_persistence.py --split train`.
