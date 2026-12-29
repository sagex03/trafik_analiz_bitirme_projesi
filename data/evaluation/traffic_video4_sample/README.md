# Ön değerlendirme örneği: traffic_video4

Bu klasör `data/raw/traffic_video4.mp4` videosundan 00:12, 00:15 ve 00:28 civarında alınan beş küçük görüntü kesitini içerir. Görünen hedefler `labels/` altında YOLO metin biçiminde elle kutulanmıştır. Sınıf kapsamları `class_scopes.json` ile sınırlandırılmıştır: otomobil/otobüs için 2 kare; yaya, motosiklet (sürücüyle birlikte) ve kamyon için birer sınıf-özel kesit. Bu kolay ve öndeki nesneleri içeren kesitler ölçüm akışını kontrol etmek için seçildi; rastgele veya temsil edici örnek değildir. Kaynak videonun lisansı doğrulanmadığı için türetilmiş görüntüler yerel kalır ve Git dışında tutulur.

Bu, etiketleme ve model ölçüm akışını denemek için hazırlanmış çok küçük, kısmi bir örnektir: **5 kesit, 10 hedef nesne**. Her sınıf kendi hedef kesitlerinde ölçülür; bu nedenle sınıflara ait AP değerleri proje geneli mAP@50 gibi birleştirilmemelidir. Buradaki precision/recall/F1 yalnızca bu karelerdeki sınıf-özel tahminleri kapsar. Kesit seçimi kolay/ön plandaki nesnelere ağırlık verdiğinden genel doğruluk çıkarımı yapılamaz. Tam değerlendirme öncesinde daha fazla rastgele ve farklı sahne/kare örneklenmeli, her karede bütün hedef sınıflar eksiksiz etiketlenmeli ve etiketler görsel olarak gözden geçirilmelidir.

İstisna olarak, otomobil ve otobüs sınıfları aynı iki kesitte (`frame_15s.jpg`, `frame_28s.jpg`) etiketlendi. Bu ortak iki-sınıf altkümesinde 4 otomobil ve 2 otobüs için her iki modelin AP@50 değeri 1,00, iki sınıfın ortalama AP@50 değeri (mAP@50) 1,00 çıktı. Bu geçerli ama çok küçük, kolay seçilmiş bir **otomobil+otobüs altküme** ölçümüdür; yaya, motosiklet veya kamyonu kapsamaz ve beş-sınıf trafik mAP'i değildir.

Yerel kutu sınıf kimlikleri: `0=car`, `1=bus`, `2=person`, `3=motorcycle`, `4=truck`. Kutu koordinatları her kırpılmış görüntüye göre normalize edilmiştir.

## Kapsam denetimi (2026-12-08)

YOLO26s ve RT-DETR-L önerileri aynı beş kırpımda GPU ile üretildi ve görsel olarak gözden geçirildi; öneriler yer-gerçeği etiketi olarak kullanılmadı. Yaya kesitinde yayanın yanında bir otomobil, kamyon kesitinde de otomobiller görünüyor. Bu hedef-dışı sınıf kutuları mevcut sınıf-özel ölçümde o sınıfın AP hesabına katılmaz; dolayısıyla bu beş görüntü **ortak beş-sınıf mAP kümesi değildir**. Motosiklet kesitinde sürücü ve motosiklet tek motosiklet nesnesi olarak etiketlenir. Yeni bir ortak mAP hesabı için aynı görüntülerde görünen bütün hedef sınıflar ayrı ayrı ve eksiksiz etiketlenmelidir.

Proje kök dizininde örnek görüntüleri yeniden üretip GPU ölçümünü çalıştırmak için:

```bash
./.venv/bin/python scripts/prepare_evaluation_sample.py
./.venv/bin/python scripts/evaluate_labeled_sample.py
```
