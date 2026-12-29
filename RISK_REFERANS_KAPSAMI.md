# Risk referansı: kaynak denetimi ve kör inceleme sırası

25 Aralık 2026. Bu belge, risk precision/recall/F1 kabul maddesi için hangi kanıtın bulunduğunu kaydeder. **Üç olay türü için bağımsız, eksiksiz yer gerçeği henüz yoktur; kabul maddesi açıktır.** Kaynakların etiket anlamını değiştirmek, eksik normal zamanları olaysız saymak veya seyrek karelerden tüm videoya etiket vermek geçerli değildir.

## Kaynakların uygunluğu

| Kaynak | Mevcut yararlı etiket | Tam kabulü engelleyen eksik |
|---|---|---|
| [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU) | Normal (A), yön/manevra (B), yakın çarpışma (C), yol kullanımı (D) klipleri ve ana olay penceresi | Nesne/çift kimliği ile üç türün ayrı, tüm klip boyunca eksiksiz olay aralıkları yok. B yalnız ters yön, D yalnız ani durma değildir. |
| [OTA](https://huggingface.co/datasets/starwit/overhead-traffic-anomalies) | Sabit kamera izleri; neredeyse çarpışma, ters yön, sert fren etiketleri | Yazarın aday havuzu incelemesi tüm videoyu eksiksiz etiketlemiyor. Yakınlaşmada ikinci nesne kimliği yok; sert fren, tamamen durma değildir. Kutu/izler sağlayıcının model çıktısıdır. |
| [ROCO](https://github.com/michigan-traffic-lab/ROCO) | Seçilmiş 101 çatışma, çoğunda çift kimliği ve zaman | Eksiksiz normal zamanlar ile video kutuları yok; üç olay türünü kapsamıyor. |
| [CADP](https://ankitshah009.github.io/accident-forecasting-traffic-camera/) | 001407 dizisinde kaynak ID 0/2 için 96–130. karelerde çarpışma etiketi | Tüm tehlikeli/normal yakınlaşmalar ile ani durma ve ters yön etiketli değil; özgün FPS doğrulanmadı. |
| [Crosswalk](https://github.com/Nanasaki-Ai/Crosswalk) | 1.972 yol vermeme ve 5.752 yol verme olayı; giriş/çıkış karesi ve olay kimliği | Etiketin anlamı yaya geçidinde yol verme; tehlikeli yakınlaşma, ani durma ve ters yönün yer gerçeği değil. |
| [FETV](https://github.com/MoyoG/FETV) | Yanlış yön ve ihlalsiz klip sınıfları | Klip düzeyi; iz kimliği ve üç risk türünün kesintisiz zaman aralıkları yok. |
| [Street Scene](https://www.merl.com/research/downloads/StreetScene) | Sabit kamerada anomali kutuları ve izleri | 17 anomali türü projenin üç risk tanımıyla bire bir aynı değil; tam veri bu projede indirilmiş değil. |
| [AI City Challenge 2021 Track 4](https://www.aicitychallenge.org/2021-data-and-evaluation/) | Sabit trafik kamerası videolarında kaza/duran araç için eğitim olay başlangıç-bitiş zamanı ve normal trafik | Etiketler kaza/duran araç düzeyinde; ters yön ve tehlikeli yakınlaşma ayrı sınıf, olay nesne/çift ID'si değil. 15 dakikalık videolar hızlı üç-tür kabulüne uygun değil. |
| [TADBench](https://github.com/UnicomAI/UnicomBenchmark/tree/main/TADBench) | Sabit gözetim kamerasında kaza/normal video kıyası; ani durma araştırmasında kullanılmış | Kaza etiketi ani durma veya üç ayrı risk türü için kesin nesne-zaman referansı değil. |

## 27 Aralık 2026 — hazır veriyle bitirme sorusu

Yeni kaynak denetimi, tek bir kamu veri kümesinin uygulamanın **tehlikeli yakınlaşma / ani durma / ters yön** tanımları için aynı anda eksiksiz, insan doğrulamalı nesne(çift)-zaman ve normal-aralık etiketlerini sağladığını doğrulamadı. OTA üçüne yakın kategoriler taşıyan en uygun yerel kaynaktır; fakat kategori 30 **sert fren**dir, tam ani durma değildir; etiketleme aday havuzuyla sınırlı olduğundan etiketsiz izleri kesin normal kabul etmek doğru değildir. AI City Track 4 ve TADBench ayrı kaza/duran araç denetimi sağlar, ancak eksik tür/kimlik kapsamını kapatmaz. Birden çok veri kümesiyle **tür bazlı** test yapılabilir; genel üç-tür F1 için tanımlar, zaman/kimlik eşlemesi ve pozitif-negatif kapsama ayrıca doğrulanmalıdır. Bu araştırma risk kabul maddesini kapatmadı.

## Gerçek kullanıcı videosunda kör inceleme paketi

Kaynak: `data/raw/traffic_video4.mp4`; SHA256 `69c01154202fdfc4d722cd8109f4bf7065c92a10aec59952062586e8eb3f78b7`; süre 31,296667 saniye; 1920×1080, 29,97003 FPS. Aralıklar: **0–8**, **8–16**, **16–24**, **24–31,296667 saniye**. Dört aralık bitişik; böylece aday bulunmayan zamanlar da inceleme kapsamına girer. Bu yalnız hazırlanmış iş sırasıdır; etiketleme tamamlandı anlamına gelmez.

Bu video için mevcut `data/annotations/risk_review_69c01154202fdfc4.json` kaydı da boş taslaktır: olay sayısı sıfır, etiketleyen/aralık/tür/tam inceleme alanları boş. Sıfır olay, incelenmiş olaysız video olarak yorumlanamaz. Hazırlanan kuyruk mevcut taslağı değiştirmez.

1. İşlenmemiş videoyu, model kutuları ve alarm tablosu kapalıyken, dört aralık boyunca normal hızda izleyin. Ani durma, izin verilen yönün tersine hareket ve gerçek tehlikeli yakınlaşma için her olayın başlangıç/bitişini ve etkilenen fiziksel nesne(ler)i kaydedin. Yoğun trafikte olağan yavaşlama ve birbirine yakın fakat çatışmayan akışı otomatik tehlike saymayın.
2. Her aralığı tekrar izleyip olay bulunmayan kısımları da gerçekten denetleyin. Görüş kapanması, kamera perspektifi veya yasal yön belirsizse `belirsiz` olarak not edin; olaysız diye zorlamayın. Yakınlaşmada iki referans nesne kimliği; diğer türlerde bir kimlik kullanın.
3. Ancak bütün aralıklar denetlendikten sonra `data/evaluation/PAIR_RISK_PROTOCOL.md` içindeki bağımsız JSON inceleme kaydını `fully_reviewed=true` olarak oluşturun. Kimlik eşlemesini ve en az bir ikinci kontrolü ayrı kaydedin. Sonra aynı video için model adaylarıyla eşleştirin; eşleşmeyen gerçek olaylar FN, fazla/tekrarlanan alarmlar FP sayılır.

Bu turda video 0, 3,125, 6,25, 9,375, 12,5, 15,625, 18,75, 21,875, 25 ve 28,125 saniyede **örnek karelerle tarandı**. Örnek karelerde belirgin çarpışma görülmedi; bu seyrek tarama kısa riskleri dışlamaz, nesne kimliği ve olay sürelerini doğrulamaz. Bu nedenle sıfır olaylı tam referans dosyası oluşturulmadı ve precision/recall/F1 hesaplanmadı.

## Bitirme ölçütü

Üç tür için tüm aralığı ve normal zamanı kapsayan bağımsız nesne/çift kimliği ile olay süresi; kaydedilmiş inceleme yöntemi; tahminlerle kimlik eşlemesi; tür bazında TP/FP/FN ve precision/recall/F1. Kaynak veya yorum eksikse ölçüm `nihai` diye raporlanmaz.
