# traffic_video4 çok bölgeli risk kalibrasyonu tanılama kıyası

2026-12-08 tarihinde YOLO26s + ByteTrack + uygulama sonrası filtrelerle aynı 938 karelik `traffic_video4.mp4` izleri üzerinde piksel uzayı ve iki ayrı yol bölgesi kıyaslandı. GPU: NVIDIA GeForce RTX 2050; yeniden üretim scripti 18,268 uçtan uca kare/sn bildirdi (938 kare için yaklaşık 51,35 sn). Risk aday eşiği 30, iz çifti sürekliliği uygulamadaki varsayılanla aynı tutuldu. Her iki yöntemde çıktı limiti 10.000 olarak ayarlandı; böylece standart ekrandaki ilk 20 satır sınırı toplam sayımı kırpmadı.

| Hesaplama | Doğrulanan iz çifti adayı |
|---|---:|
| Kalibrasyonsuz piksel uzayı | 307 |
| Yaklaşık iki bölgeli yol düzlemi | 65 |

İki bölgenin köşe koordinatları ile yaklaşık genişlik/uzunluklar [`traffic_video4_calibration_zones.json`](traffic_video4_calibration_zones.json) içinde, makine çıktısı ise [`traffic_video4_calibrated_risk_diagnostic.json`](traffic_video4_calibrated_risk_diagnostic.json) içindedir. Tekrarlamak için proje kökünden:

```bash
.venv/bin/python scripts/evaluate_traffic_video4_calibration_diagnostic.py
```

Bu bir **tanılama kıyasıdır, başarı metriği değildir**. Kalibrasyon alanları video karesinden yaklaşık seçildi; yol uzunluk ve genişlikleri ölçülmedi. Kalibrasyon, kapsam dışı izleri ve farklı yol bölgeleri arasındaki eşleşmeleri de çıkardığı için aday sayısındaki azalma yanlış alarm azalması/precision artışı olarak yorumlanamaz. Riskli ve risksiz iz çiftlerinin yer-gerçeği etiketleri olmadan precision, recall veya F1 hesaplanamaz. Daha ileri geçmek için ölçülmüş kamera geometrisi ve aynı videodaki olay/iz çifti etiketleri gerekir.
