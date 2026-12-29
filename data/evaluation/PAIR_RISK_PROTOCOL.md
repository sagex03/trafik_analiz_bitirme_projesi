# Olay türü, nesne kimliği ve zaman üzerinden risk değerlendirmesi

Uygulama, takip JSON’undaki `event_candidates` ve birleşik rapordaki `analiz.tum_risk_olay_adaylari` içinde yakınlaşma, ani durma ve ters yön adaylarını saklar. Eski `risk_events` alanı yalnız yakınlaşma bölümlerini korur. En yüksek 20 çiftlik ekran tablosu inceleme kısayoludur; tam olay listesi değildir. Bir çift için 0,5 saniyelik pencereye en az üç aday kare düşmesi gerekir. Desteklenen gözlemler arasında 0,5 saniyeden uzun boşluk varsa yeni bölüm başlar. Başlangıç/bitiş yalnız gözlenen aday aralığıdır. Saatlik grafik bölümü başlangıç saatine atar; saat sınırını aşan bölüm bir kez sayılır.

Kaydedilmiş `traffic_video4_tracking/predictions.json` üzerinde 938 kare yeniden hesaplandı: 20 çiftlik ekrana karşı 360 bölüm bulundu. `traffic_video4_risk_episodes.json` kaynak tahmin SHA256 değerini, bütün bölümleri ve saatlik özeti taşır. Bu sayı geometrik aday sayısıdır; insan tarafından doğrulanmış tehlike sayısı değildir.

## Bağımsız etiketleme koşulu

Web arayüzünde video bilgilerinin altındaki **Tüm videodan bağımsız risk olayı etiketle** bölümünü açın. Etiketleyen adını ve inceleme aralığını girin; incelediğiniz olay türlerini seçin. Her satırda olay türü ve başlangıç/bitiş saniyelerini girin. Yakınlaşma için iki farklı referans nesne adı; ani durma/ters yön için yalnız birinci nesne adını girip ikinciyi boş bırakın. Taslak olarak kaydedebilirsiniz. Tüm aralık gerçekten incelendikten sonra iki inceleme beyanını işaretleyip kaydedin. Sonraki açılışta kayıt yüklenir; **Bağımsız risk etiketlerini indir (JSON)** düğmesi aşağıdaki sözleşmeye uygun dosyayı verir. Normal bir aralıkta olay tablosu boş kalabilir. Bu beyanlar insan kontrolünün doğruluğunu otomatik kanıtlamaz.

Etiketler `data/annotations/pair_reference_<tam-video-SHA256>.json` yolunda tutulur; model veya yaya çözünürlük ayarı değişince ayrılmaz. Kayıt geçici dosyadan atomik olarak değiştirilir. Süre aralığı dışındaki olaylar, aynı nesnenin çiftin iki tarafına yazılması ve birebir yinelenen olay satırları reddedilir. Model tahminleri referans kimliklerine eşlenmeden bu referansla ölçülemez; arayüz model önerileriyle tabloyu otomatik doldurmaz.

Etiketleyen kişi model alarmını görmeden tüm değerlendirme aralığını izlemeli; seçtiği türlerdeki her riskli olayın referans kimliğini/kimliklerini ve zaman aralığını kaydetmelidir. Modelin kaçırdığı olaylar da listeye girer. Referans kimlikleri tespit modelinin kimliklerinden bağımsız belirlenir; tahminler aynı referans kimliklerine eşlenir. Yalnız önerilen adayların etiketlenmesi tüm-video recall ölçemez. İz ID eşlemesi ve etiketlerin doğruluğu ayrıca denetlenmelidir.

Yer-gerçeği JSON biçimi (aşağıdaki içerik yalnız biçim örneğidir, gerçek etiket değildir):

```json
{
  "video_sha256": "aynı kaynak videonun SHA256 değeri",
  "identity_space": "reference",
  "schema_version": 2,
  "reviewed_event_types": ["approach", "sudden_stop", "wrong_way"],
  "independent_review_declared": true,
  "fully_reviewed": true,
  "reviewer": "bağımsız etiketleyen",
  "reviewed_interval_seconds": [0, 30],
  "events": [
    {"event_type": "approach", "track_ids": ["vehicle-A", "pedestrian-B"], "start_seconds": 8, "end_seconds": 10},
    {"event_type": "sudden_stop", "track_ids": ["vehicle-A"], "start_seconds": 12, "end_seconds": 13},
    {"event_type": "wrong_way", "track_ids": ["vehicle-C"], "start_seconds": 16, "end_seconds": 20}
  ]
}
```

Tahmin JSON'u aynı `video_sha256` ve `identity_space: reference` alanlarını taşır. `events` listesinin her satırında `event_type`, türe uygun bir/iki referans ID ve `start_seconds`/`end_seconds` bulunur. Yalnız yakınlaşma tahmininde `peak_score` gerekir. Ani durma/ters yön kendi kural kararıyla değerlendirilir; yapay bir 100 puan atanmaz. Ani durma tahmin aralığı hız değişiminin öncesi/sonrası kanıt penceresidir; ters yön aralığı gözlenen iz süresidir. Bunlar fiziksel tehlikenin doğrulanmış süresi değildir. Web uygulamasının indirdiği `identity_space: model` dosyası kimlik eşlemesinden önce değerlendiriciye verilirse reddedilir.

## Web arayüzünde ölçüm

Tam video analizi sonrasında **Bağımsız etiketlerle risk precision / recall / F1** bölümünü açın. Referans inceleme taslaksa hesaplama kapalıdır. Tam inceleme varsa tablodaki takip ID'lerini kutulu videodan kontrol edin ve karşılarındaki referans nesne adlarını seçin. Referansta bulunmayan nesneleri boş bırakın. Aynı fiziksel nesneye ait parçalanmış takip ID'leri aynı referans adına bağlanabilir. Bir takip ID'si farklı zamanlarda farklı nesneleri temsil ediyorsa bu basit eşlemeyle ölçüm yapılamaz; zaman aralığına göre kimlik eşlemesi gerekir.

Kimlik kontrolünü onaylayıp **Bağımsız risk ölçümünü hesapla** düğmesine basın. Karşılığı olmayan alarmlar silinmez; iki model ID'sinin aynı referans nesnesine bağlandığı sahte çiftler de FP adayı olarak korunur. Hiçbir model tahmini olmayan gerçek olaylar FN sayılır. Sonuçlar yalnız incelenen aralığı kapsar. Eşleme, eşikler, incelenen aralık, etiketleyen ve kanıt özeti indirilebilir JSON'da bulunur; precision/recall/F1 birleşik analiz raporunun `basari_olcutleri.bagimsiz_olay_turu_risk_precision_recall_f1` alanına eklenir. Genel satır toplam TP/FP/FN üzerinden mikro precision/recall/F1; her tür ayrıca `per_event_type` içinde gösterilir. Eski `bagimsiz_cift_zaman_risk_precision_recall_f1` alanı yalnız yakınlaşma kapsamlı ölçümlerde doldurulur. Bu alan, yalnız model adaylarına verilmiş etiketlerin metriğinden ayrıdır.

Referans etiketler, model analizi veya üretilen olaylar değişirse önceki eşleme sonucu kullanılmaz. Sonuç açıkça hesaplandığı eşikleri gösterir; eşik girişini değiştirdikten sonra yeniden hesaplama gerekir. Etiketleri ve eşlemeyi bağımsız kontrol eden kişi olmadan arayüzde hesaplanmış bir sayı, bağımsız doğruluk kanıtı sayılmaz.

```bash
.venv/bin/python scripts/evaluate_pair_risk.py referans.json eslenmis_tahmin.json \
  --output data/evaluation/pair_risk_metrics.json --threshold 60 --temporal-iou 0.1
```

Varsayılan yakınlaşma puanı eşiği 60’tır; ani durma/ters yöne uygulanmaz; zaman IoU eşiği değerlendirme öncesi sabitlenmelidir. Bir eşleşme aynı olay türünü, aynı referans kimliğini/çiftini (çift sırasından bağımsız) ve gerekli zaman IoU’sunu sağlamalıdır. Ani durma ile ters yön, aynı nesne ve zaman olsa bile birbirini karşılayamaz. Maksimum sayıda bire bir eşleştirme yapılır. Eşleşmeyen referans olay FN, eşleşmeyen tahmin FP sayılır; yinelenen alarmlar bir TP'ye birden çok kez bağlanamaz. İncelenen zaman aralığı dışındaki tahminler sayıca ayrıca bildirilir, sınıra taşan tahminler aralık içine kırpılır. Ayrık aralıklar veya birden çok video ayrı değerlendirilmelidir. Hiç pozitif veya hiç tahmin olmadığında tanımsız precision/recall `null` döner.

Bu araç ölçüm altyapısını sağlar; bağımsız gerçek etiketlerin yerini tutmaz. Yalnız `reviewed_event_types` içindeki türler puanlanır; kapsam dışı tür tahminleri ayrıca sayılır, FP/FN’ye katılmaz. Tür alanı olmayan eski etiketler yalnız yakınlaşma kapsamındadır; eski etiketler yeni türlerde sessizce olaysız referans sayılmaz. Eski analiz yeni tür adaylarını kaydetmemişse web ölçümü yeniden analiz ister. Yeni tür-bazlı incelemelerde bağımsız inceleme beyanı ve yinelenmeyen referans kayıtları zorunludur.

Yazılım doğrulaması: `scripts/verify_typed_risk_evaluation.py`. Çıktısı `typed_risk_evaluation_check.json` sentetik sözleşme/UI/CLI kontrolüdür, gerçek risk başarımı değildir. Gerçek GPU analizinde üç türün aktarımı `motorcycle_gap_output/gpu_check.json` ile kontrol edilir; bu da insan referansının yerini tutmaz.

## Başka bilgisayarda hazırlanan etiketleri içe alma

1. Aynı kaynak videoyu web uygulamasında seçin. Etiketleme ve içe aktarma için GPU gerekmez; tespit/takip analizi GPU gerektirir.
2. **Tüm videodan bağımsız risk olayı etiketle** bölümünde **Dışarıda hazırlanmış bağımsız etiketleri yükle (JSON)** alanından dosyayı seçin. Diğer inceleyici aynı uygulamadaki JSON indirme düğmesini kullanabilir; etiketleri yeniden yazmak gerekmez.
3. Etiketleyen, taslak/tam inceleme durumu, olay sayısı, türler ve saniye aralığını gözden geçirin. **Bu etiketleri içe aktar** düğmesine basın. Mevcut kayıt varsa düğme **Mevcut kaydı bu dosyayla değiştir** adını alır.

Video SHA256 değeri, dosya sürümü, referans kimlik uzayı, tek/çift nesne sayısı, sonlu zamanlar, video süresi, yinelenen olaylar ve gerçek true/false alanları doğrulanır. Model tahmin dosyası veya başka videonun etiketi reddedilir. Eski dosyanın yalnız yakınlaşma kapsamı korunur; taslak dosya kendiliğinden tam inceleme olmaz. Dosyadaki beyanlar insan incelemesinin gerçekten doğru yapıldığını kanıtlamaz.

Kayıt değiştirilmeden önce önceki baytlar `data/annotations/history/` altında video kimliği ve içerik özetiyle saklanır. Aynı içerik yeniden kaydedilince gereksiz sürüm oluşturulmaz. Önceki JSON aynı içe aktarma alanından geri alınabilir. Geçersiz yeni veri mevcut kaydı değiştirmez; bozuk/eski kayıt da sağlam bir dosyayla onarılırken önceki hali korunur.

Doğrulama: `scripts/verify_reference_import.py`; çıktı `reference_import_check.json`. Testler geçici klasörde yapay yazılım örnekleri kullanır; projeye gerçek insan referansı eklemez.

## Veri kaynağı denetimi

[I see you resmî deposunun](https://github.com/hvzzzz/Vehicle_Trajectory_Dataset) yayımladığı iki birleşik CSV indirildi. 137.569 yaya, 132.701 araç yörünge satırı ve dosya başına 159 farklı klip değeri var. Sütunlar `clip,id,frame,latitude,longitude`; tehlikeli/tehlikesiz çift etiketi bulunmuyor. Depodaki toplam sınıf sayıları tek tek çiftlere atanamaz. Bu nedenle bu CSV'lerle risk P/R/F1 raporlanmadı. Kaynak dosya boyutları ve SHA256 değerleri `i_see_you/source_audit.json` dosyasında; ham dosyalar Git dışında tutulur.
