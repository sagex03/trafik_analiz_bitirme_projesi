# Risk değerlendirmesi neden takıldı? — 25 Aralık 2026

## Kök neden

1. **Yanlış örnek seçimi:** 31,3 saniyelik `traffic_video4.mp4` yoğun normal akışı gösteriyor; kısa kare taramasında açık bir risk olayı görülmedi. Tam izlenip olaysız olduğu doğrulansa bile yalnız negatif video, üç tür için recall/F1 sağlayamaz.
2. **Eksik pozitif sınıflar:** Yerel Roundabout-TAU test videolarının 8/8 A (normal) ve 19/19 C (yakın çarpışma) klibi var, ancak resmî 10 B (yön/manevra) ve 5 D (olağandışı yol kullanımı) klibinden hiçbiri yoktu. Dolayısıyla test setinde ters yön ve durma olayını görsel olarak inceleyemiyorduk.
3. **Etiket anlamı uyuşmuyor:** B sınıfı genel olarak yanlış dönüş/şerit değişimi de içerir; her B ters yön değildir. D sınıfındaki yaya için durma, ani/acil durma değildir. OTA'nın “sert fren” etiketi de tamamen durmayı kanıtlamaz. Bu etiketleri doğrudan üç risk türüne dönüştürmek hatalı F1 üretir.
4. **Eksik ayrıntı:** Resmî klip sınıfı/ana olay zamanı, uygulamanın istediği nesne kimliği, çift kimliği ve tam başlangıç/bitiş için yeterli değil. Yalnız modelin alarm verdiği anları incelemek kaçırılan olayları (FN) gizler.
5. **Süreç hatası:** Uygun tek bir “mükemmel” açık veri kümesi aramak yerine mevcut pozitif ve negatif kısa videolarda kör, tür bazlı incelemeyi başlatmalıydık. Bu arama ve %98 planlama yüzdesi kabul kanıtı üretmedi.

## En kısa dürüst çözüm

1. **Olay türü başına küçük, ayrı test:** Normal A + yakın çarpışma C videoları zaten mevcut. Resmî açıklamasında açıkça yanlış yön yazan B klibi `no4_cat23_sev4.mp4` indirildi: 9,795918 sn, 4,9 FPS, 3.840×2.160; SHA256 `d153510c648456fad3bf54bd69f98706f0a7d66ef0c8f5d881e340206afd2a24`. Kaynak ana olay penceresi `[0,10]`; bu **ayrıntılı risk etiketi değil**. Kaynak kanıtı `data/evaluation/roundabout_tau/wrongway_review_source.json`.
2. **Ani durma için uygun gerçek pozitif bul:** Normal yol verme veya yalnız sert fren örneğini pozitif sayma. Videoda belirgin ve ani hareketsiz kalma olayı olan kısa klip seç; bağımsız kişi olay tanımını ve anını doğrulasın. Bulunmazsa bu türün F1'i “ölçülmedi” kalsın.
3. **Kör inceleme:** Her seçili videonun tamamını model kutuları ve risk listesi kapalıyken izle. Her türde tüm pozitifleri, fiziksel nesne kimliğini/çiftini, başlangıç ve bitiş saniyesini kaydet; normal aralıkları da kapsa. Belirsiz olayları zorla negatif yapma. Referansı video SHA256 ile bağla. Bir ikinci inceleyici kritik etiketleri denetlesin.
4. **Aynı videoda model karşılaştırması:** Mevcut web arayüzü/`scripts/evaluate_pair_risk.py` ile model kimliklerini referansa eşleştir; her tür için TP/FP/FN ve P/R/F1 hesapla. Farklı kliplerin olay sayılarını toplayarak tür bazında mikro toplam raporla; eşikleri test videolarında ayarlama.

Bu yaklaşım veri indirme ve altyapı kurma tekrarını azaltır. **Şu anda yalnız hazırlık/teşhis yapıldı; tam bağımsız üç tür etiketleri ve F1 henüz yok.**

## 26 Aralık — resmî ters yön klibinin gerçek uygulama sonucu

`no4_cat23_sev4.mp4` ham görüntüsü model kutuları olmadan gözden geçirildi. Resmî açıklama, kırmızı noktayla işaretlenen aracın iç çıkış şeridinde normal yönün tersine ilerlediğini belirtiyor. İşlenmiş videoda bu araç bu koşuda `oto #25` olarak izlendi; 1,43–9,59 saniyelerinde 34 karede göründü. GPU/Streamlit hattı 640 px'te 48 kare işledi ve **hiç ters yön alarmı üretmedi**. Sol görüntü yarısında 5 kararlı iz ve %100 uzlaşma, sağ yarıda 10 iz fakat yalnız %60 uzlaşma var; kuralın %70 koşulu sağlanmadı. 1280 px karşılaştırmasında sağ yarı uzlaşması %50 ve alarm yine yoktu. Bu, çözünürlükten çok döner kavşağı iki görüntü yarısına ayıran yön modelinin sınırlamasıdır.

Uygulama artık böyle bir bölgede alarm çıkmazsa “güvenli” ima eden kısa mesaj yerine **değerlendirilemeyen bölge uyarısı** gösterir; birleşik JSON kapsam özetini taşır. Gerçek AppTest'te uyarı görüldü. Kanıt `data/evaluation/roundabout_tau/wrongway_app_diagnostic.json`. Bu klibin resmî açıklaması tam nesne/zaman yer-gerçeği sağlamaz; 0 alarm, bütün risk türlerinin bağımsız F1 ölçümü değildir. Ters yönü gerçekten yakalamak için aynı kameranın yasal şerit/rota yönü veya yeterli ayrı normal akış referansı gerekir.
