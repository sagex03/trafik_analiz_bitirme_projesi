# Roundabout-TAU test seti

Bu klasör, [Roundabout-TAU](https://huggingface.co/datasets/yl4300/Roundabout-TAU)
veri kümesinin resmi test bölümü etiketlerini içerir. Veri kümesi kartı MIT lisansı
bildiriyor; dağıtım ve atıf için kaynak kartı kontrol edilmelidir.

Train bölümünün kategori ve zaman penceresi etiketleri de aynı klasörde bulunur;
resmî train etiketlerinde 300 klip vardır (A: 58, B: 75, C: 134, D: 33). Ayrı
validation bölümü yayımlanmadığı için eşik kalibrasyon örneği train içinden seçilir.
Bu proje, eşik kalibrasyonunda kullanılan 40 train klibinden ayrı, sabit seed'li 20 C + 20 A
altkümesini yerel doğrulama için ayırır; resmi veri kümesinin yayımladığı bir validation split değildir.

- Test etiketi: 42 sabit trafik kamerası klibi (A: normal 8, B: yön/manervra 10,
  C: yakın çarpışma/çarpışma 19, D: anormal yol kullanımı 5).
- Yaklaşma/çarpışma olay ölçümü için A ve C seçilir: 27 klip. C sınıfındaki 19
  klibin olay zaman aralıkları ayrıca sağlanmıştır.
- Bu etiketler olay/klip düzeyindedir. Araç çifti, kutu, takip kimliği veya
  nesne düzeyinde risk doğruluğu ölçmez; bu nedenle nesne-çifti precision/recall/F1
  olarak raporlanmamalıdır.
- `scripts/evaluate_roundabout_tau_risk.py` mevcut YOLO26s + ByteTrack ve uygulama
  sonrası filtrelerle 5–100 aralığında 5 puan adımlı eşik taraması yapar. Bir risk
  adayının en az 3 karede, 0,5 saniye içinde sürmesini ister. Süreyi makul tutmak için her 5. kareyi alır;
  hareket hızı kaynak FPS / 5 ile zaman ölçeğine çevrilir. Bu, uygulamanın tam kare
  video çıktısından farklı bir benchmark örneklemesidir ve raporda açıkça belirtilir.
- Veri kümesinde ayrı validation split yok. Train bölümünden sabit seed ile 20 C +
  20 A klip seçmek için:

  ```bash
  .venv/bin/python scripts/prepare_roundabout_tau_test.py --split train --list-only
  .venv/bin/python scripts/prepare_roundabout_tau_test.py --split train
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py train
  ```

  Kalibrasyon sonuçları `risk_calibration.json` içinde saklanır. Resmî test seti
  kalibrasyon kliplerini hariç tutan bağımsız train holdout'u hazırlamak için:

  ```bash
  .venv/bin/python scripts/prepare_roundabout_tau_test.py --split train --seed 2027 \
    --exclude-manifest data/raw/roundabout_tau_train_calibration/manifest.json \
    --output-dir data/raw/roundabout_tau_train_validation --max-mb 800
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py validation
  ```

  Doğrulama çıktısı `risk_validation.json` içindedir; eşik bu gruptan seçilmemelidir.
  Kısa kliplerde her kareyi koruyan adil örnekleme kıyası için hem kalibrasyon hem holdout'ta
  şu ek değerlendirme kipini çalıştırın:

  ```bash
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py train linear yolo26s.pt adaptive
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py validation linear yolo26s.pt adaptive
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py train linear yolo26s.pt adaptive regression
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py validation linear yolo26s.pt adaptive regression
  ```

  `adaptive` kipi 15 saniyeye kadar stride 1, 15–60 saniye arası stride 2, daha uzun kliplerde
  stride 5 kullanır; raporlar `_adaptive.json` sonekiyle yazılır. Örnekleme değiştiğinde kalibrasyon
  ve holdout aynı kipte ölçülmelidir. Son parametre isteğe bağlı `pairwise` (varsayılan) veya deneysel
  `regression` hız kestirimidir; regression seçilirse rapor adında `_regression` soneki bulunur. Deneysel
  regresyon holdout'ta temel yöntemi geçmediği için web uygulamasının varsayılanı değildir.
  Resmî test seti ölçümü için test kliplerini hazırladıktan sonra şu komut çalıştırılır:

  ```bash
  .venv/bin/python scripts/evaluate_roundabout_tau_risk.py test
  ```

  Test eşik taramasını kalibrasyon yerine kullanmayın.
- 7.1 GB arşivin tamamı indirilmez. Yalnızca seçili A/C klipleri almak için:

  ```bash
  .venv/bin/python scripts/prepare_roundabout_tau_test.py --list-only
  .venv/bin/python scripts/prepare_roundabout_tau_test.py
  ```

  İkinci komut, varsayılan olarak seçili arşiv içeriği 600 MB'ı aşarsa durur.
  İndirilen ham klipler `data/raw/roundabout_tau_test/` altında tutulur ve Git'e
  eklenmez. İndirme için internet bağlantısı gerekir; kurulum/paket eklemesi yoktur.

Kaynak makale: [Roundabout-TAU](https://arxiv.org/html/2603.19098).
