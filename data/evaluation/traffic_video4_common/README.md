# Ortak kapsamlı değerlendirme hazırlığı

Bu klasör, `traffic_video4.mp4` içinden sabit aralıklarla çıkarılmış kareleri elle etiketleyerek ortak bir test kapsamı kurmak içindir. Kare örnekleme tekrarlanabilir; ancak örneklenen görüntüler **henüz etiketli değildir** ve bu klasör şu an mAP/precision/recall üretmek için kullanılamaz. `images/` içeriği kaynak videonun lisansı doğrulanana kadar yerel tutulur ve Git dışında bırakılır.

Proje kökünde çalıştırma:

```bash
./.venv/bin/python scripts/sample_evaluation_frames.py
```

Varsayılan olarak her 3 saniyede bir kare çıkarılır. Aralığı değiştirmek için `--interval 5` gibi bir değer verilebilir. `manifest.json`, kaynak video özelliklerini ve seçilen saniyeleri kaydeder. Etiketleme sırasında her görüntüde görünen tüm hedef nesneler (`car`, `bus`, `person`, `motorcycle`, `truck`) kutulanmalıdır; ancak bundan sonra iki model aynı karelerde karşılaştırılmalıdır.

İsteğe bağlı olarak GPU ile YOLO26s kutu önerileri üretilebilir:

```bash
./.venv/bin/python scripts/suggest_evaluation_labels.py
```

`proposals_yolo26s.json` ve `proposal_previews/` içeriği yalnızca etiketlemeye yardımcı taslaklardır. Modelin önerdiği her kutu elle doğrulanmalı, hatalı sınıf/kutu düzeltilmeli ve modelin kaçırdığı nesneler eklenmelidir. Bu dosyalar yer-gerçeği etiketi olarak doğrudan değerlendirmeye verilmemelidir.

## Eksiksiz beş sınıf ölçümü

Her kare için `labels/<görüntü-adı>.txt` dosyasında YOLO biçimini kullanın: `sınıf_id x_merkez y_merkez genişlik yükseklik`. Koordinatlar 0–1 aralığında normalize edilir. Sınıf ID sırası `0=car, 1=bus, 2=person, 3=motorcycle, 4=truck` şeklindedir. Karede görünen bütün hedef nesneler etiketlenmelidir; motosiklet ve üzerindeki sürücü tek `motorcycle` kutusudur. Kısmen kadraj dışında kalan nesneler de görünür nesne olarak kutulanır. Belirsiz veya seçilemeyen nesneleri etiketlemeyin; bu tür kareleri/nesneleri inceleme notunda belirtin ve kapsamı sessizce eksik saymayın.

Fareyle kutu çizmek için ek paket kurmadan yerel etiketleme sayfasını açın:

```bash
./.venv/bin/python scripts/traffic_annotation_server.py
```

Tarayıcıda `http://127.0.0.1:8765` adresine gidin. Kareler arasında ilerleyin, sınıfı seçip her nesneyi dikdörtgenle çizin; uzaktaki araçları yakınlaştırma kaydırıcısıyla büyütün. **Kaydet** her kareyi YOLO biçiminde yazar. Kareyi baştan sona gözden geçirince “eksik nesne yok” kutusunu ayrıca işaretleyin; sadece öneri kutularına bakmak yeterli değildir. Etiketleyen adı ve 11 karenin tamamı gereklidir. İşiniz bitince terminale dönüp `Ctrl+C` ile sayfayı kapatın. Sunucu yalnızca bu bilgisayarda (localhost) erişilebilir.

`annotation_review.json` başlangıçta tamamlanmamış inceleme şablonudur. Yerel arayüz kutuları ve kare başına tamamlandı beyanını kaydeder; global `human_reviewed` ve `labels_complete` işaretlerini yalnız bütün kareler ve beş sınıf koşulu karşılanınca açar. Bu, etiketleyenin eksiksizlik beyanını kayda geçirir; model tahminleriyle otomatik doğrulama yapmaz. Tahmin kutularını etiket olarak saymayın.

Önce yalnızca kapsamı denetleyin:

```bash
./.venv/bin/python scripts/evaluate_traffic_video4_common.py --validate-only
```

Doğrulama geçtikten sonra iki dedektörü aynı tam karelerde, RTX GPU zorunlu olacak şekilde ölçün:

```bash
./.venv/bin/python scripts/evaluate_traffic_video4_common.py
```

Karşılaştırma IoU=0.50'de 101 noktalı AP@50 ve güven eşiği 0.25'te sınıf bazlı precision/recall/F1 üretir. Sonuç `common_five_class_metrics.json` dosyasına yazılır. Eksik etiket veya CUDA erişimi varsa ölçüm durur; CPU'ya düşmez ve model ağırlıklarını otomatik indirmez. Şu anki şablon bilinçli olarak tamamlanmadığı için bu komut bir mAP sonucu üretmemelidir.
