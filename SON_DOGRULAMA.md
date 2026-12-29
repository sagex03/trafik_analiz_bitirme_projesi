# Trafik analizi prototipi — son doğrulama

## Tespit ve takip

Aynı 22.000 MIO-TCD görüntüsü ve aynı beş sınıfla ölçülen mAP@50:

| Model | mAP@50 |
|---|---:|
| YOLO26s | %33,27 |
| RT-DETR-L | %49,34 |

Bu, resmî etiketli eğitim havuzundan ayrılmış değerlendirme bölümüdür. Kamera kimliği bilinmediğinden kamera bazında ayrım doğrulanamadı. Minibüs ve panelvan ayrı sınıf olarak ölçülmedi. Kaynak [MIO-TCD karşılaştırması](data/evaluation/mio_tcd_subset/model_comparison.json).

UA-DETRAC testindeki iki sahnede 1.490 kare ve 44 araç izi için IDF1 0,802, HOTA 0,691 ölçüldü. CADP 001407'nin 221 karesinde uygulama filtreleriyle IDF1 0,7232 ve HOTA 0,6468 ölçüldü. Yaya, motosiklet ve kamyon sonuçları ayrı veri kapsamlarına bağlıdır. Kaynaklar [kabul kontrol listesi](KABUL_KONTROL_LISTESI.md) ve [CADP ölçümü](data/evaluation/public_references/cadp_summary.json).

## Minibüs ve panelvan

Dondurulmuş YOLO26s özellikleri üzerinde beş sınıflı bir kutu sınıflandırıcısı eğitildi. Eşik seçimi MIO doğrulamasında yapıldı. Beşiktaş, Harem ve Tokat referansları eğitim ve eşik seçimi dışında tutuldu.

| Sabit kamera referansı | Sınıf | Doğru | Kaçan | Diğer etiketli kutularda yanlış |
|---|---|---:|---:|---:|
| Beşiktaş | Minibüs | 0 | 4 | 0 |
| Harem/Tokat | Minibüs | 0 | 1 | 0 |
| Harem/Tokat | Panelvan | 2 | 3 | 0 |

Kutu sayıları aynı aracın birden fazla karesini içerebilir. Referanslar yalnız seçili araçları kapsar. Aday canlıya alınmadı. Kaynak [pilot sonuçları](data/evaluation/minibus_besiktas_pilot/minibus_panelvan_refiner.json).

## Risk ve kabul kapsamı

OTA'da aktör/zaman bazında kısmi ters yön tanılaması 4 eşleşme, 6 eşleşmeyen alarm ve 3 kaçırılan etiket verdi. Precision %40, recall %57,14, F1 %47,06. Kaynak [ayrık ters yön tanılaması](data/evaluation/ota_risk/reference_flow_module_metrics.json).

Üç risk türü için bağımsız, eksiksiz precision/recall/F1 kabulü açık. Kısmi etiketlerde eşleşmeyen alarm, videonun tamamı gözden geçirilmeden kesin yanlış alarm olarak değerlendirilemez. Ayrı minibüs ve panelvan kabulü, sabit kameralarda yeterli sayıda güvenilir ve birbirinden farklı araç örneği gerektiriyor.

## Güncel GPU ve canlı bağlantı testi

Aynı 4 saniyelik 60 karelik trafik kesitinde, 640 piksel model girişiyle RTX 2050 üzerinde uçtan uca hız YOLO26s için **48,44 FPS**, RT-DETR-L için **13,02 FPS** oldu. Ölçüm analiz ve MP4 kodlama süresini kapsar. Canlı Tokat denemesinde yeniden bağlantı öncesi 283, sonrasında toplam 403 kare işlendi. Yeniden bağlantı süresi dahil 8,9 FPS ölçüldü. Sayaç 0'dan 5'e çıktı. Sıfırdan farklı birikmiş sayacın aynı canlı denemede korunması ölçülemedi. Bağlantı geçişinde sayaç ve risk geçmişinin korunması önceki kontrollü denemelerde kontrol edildi. Kaynak [RTX 2050 çıktısı](data/evaluation/current_gpu_release_check.json).

## Ek veri kaynağı denetimi

Yazarın [DhakaAI arşivindeki](https://www.kaggle.com/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset) 3.003 eğitim XML'inden sabit rastgele tohumla 80 dosya incelendi. İki görüntüde 3 `minibus` etiketi bulundu. Ayrıca 16 `van` ve 19 `minivan` etiketi var. Bu iki sınıfın panelvan ile görsel eşdeğerliği doğrulanmadığı için otomatik dönüşüm yapılmadı. Bu denetim eğitim girdisi olarak kullanılmadı. [Örnekleme kaydı](data/evaluation/minibus_besiktas_pilot/dhakaai_label_audit.json).

İkinci Tokat koşusunda, ilk geçiş sayıldıktan sonra yalnız testin FFmpeg okuyucusu durduruldu. Uygulama kendiliğinden yeniden bağlandı. İşlenen kare sayısı 916'dan 922'ye çıktı, birikmiş bir geçiş korundu.

## Yön referansı olmayan kavşak videosu

Ham 8,37 saniyelik kavşak kaydı incelendi. Önceki tahminde gümüş otomobil, kavşaktan gidiş yönünde çıkmasına rağmen ters yön adayı verilmişti. Görüntü yarısındaki baskın hareket, kavşaktaki izinli yolu tanımlamıyor. Dosya analizinde ters yön artık kamera yön referansı ile değerlendirilir. Aynı 251 kare RTX 2050'de yeniden işlendi. Önceki kayıt 2 ters yön adayı içeriyordu. Güncel sonuç, referans eksikliğini bildiriyor ve bu tür için aday üretmiyor. Bu karşılaştırma gerçek ters yön olaylarının yakalanma oranını ölçmüyor. [Çalıştırma kaydı](data/evaluation/unconfigured_wrong_way_gpu_check.json).

DhakaAI XML örneklemesinden 38 araç kutusu görsel olarak incelendi. `minibus` içinde okul servisi tipi araçlar, `van` içinde yan camlı yolcu araçları var. `van` etiketini doğrudan panelvan yapmanın bizzat bu örneklerde sınıf hatası üreteceği görüldü. BIT-Vehicle'ın yazar kaynaklı indirme adresi bu oturumda DNS üzerinden açılamadı. NSVD erişilebilir bir sabit kamera kaynağı, ancak yayımlanan sınıf şeması ayrı minibüs ve panelvan referansı vermiyor. [BIT-Vehicle yayını](https://wu-yuwei-bit.github.io/paper/TITS2015_Vehicle_Type_Classification_Using_a_Semisupervised.pdf) · [NSVD yayını](https://doi.org/10.3390/vehicles8100229).
