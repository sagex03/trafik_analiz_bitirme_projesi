# ROCO yakınlaşma kuralı pilotu — 25 Aralık 2026

[ROCO'nun yayımladığı örnek küme](https://github.com/michigan-traffic-lab/ROCO)
seçilmiş trafik çatışmalarının araç yörüngelerini ve çatışan araç çiftlerini
içerir. Bu pilot, uygulamanın **yakınlaşma kuralını** kaynak izler üzerinde
denetler; web uygulamasının video tespiti/takibi ölçümü değildir.

## Yöntem

- 101 olaydan 91'inde iki araç kimliği mevcut. Olay zamanının ±5 saniyesinde
  aynı karede en az üç kez görünen 89 çift değerlendirilebilir kabul edildi.
- Kaynak enlem/boylamı olay içi yerel metre düzlemine dönüştürüldü. Kaynakta
  video kutuları olmadığından yalnız kuralın çalışabilmesi için 1,8 m araç eni
  ve 4 m kutu yüksekliği varsayıldı; bunlar ölçülmüş araç boyutları değildir.
- Kaynağın yaklaşık 2,5 kare/sn örneklemesi korundu (ölçülen ortanca aralık
  0,399947 sn). Araya yapay kare veya olay etiketi eklenmedi.
- Kaynak yalnız olay anı veriyor; başlangıç/bitiş vermiyor. Önceden belirlenen
  ±2 ve ±5 saniyelik denetim pencerelerinde aynı araç çiftinin puanı 30/60
  geçen doğrulanmış bölüm arandı. Pencereler resmî olay aralığı değildir.

## Gözlem

| Kontrol | Çift sayısı |
|---|---:|
| Olay anı ±5 sn içinde en az 3 ortak kare | 89 |
| En az bir geometrik yakınlaşma adayı | 33 |
| En az bir ham karede puan ≥30 | 13 |
| Puan ≥30 için üç karelik süreklilik | 0 |
| Aynı çift ve olay zamanında doğrulanmış alarm (±2/±5 sn) | 0 |

İlk kodda üç kareyi 0,5 saniyeye sığdırma koşulu 2,5 FPS'te matematiksel olarak
imkânsızdı. Pencere düşük FPS'te en az iki kare aralığını kapsayacak biçimde
düzeltildi; sürekli yaklaşan yapay çift bulundu, güvenli ayrık çift elendi.
Gerçek ROCO çiftlerinde yine doğrulanmış alarm çıkmadı. Kalan sorunun en az
bir kısmı tekil yüksek puanlı karelerin süreklilik göstermemesidir. Kuralın
mesafe ve yörünge koşulları da birçok çifti eliyor. Bu testin sonucuna göre
puan veya süreklilik eşiği değiştirilmedi.

## Sınır

ROCO örneği seçilmiş pozitif çatışmalardan oluşur; tüm normal aralıklar
bağımsız etiketli değildir. Bu nedenle yanlış alarm, precision ve F1
hesaplanamaz. Bu **0/89**, web uygulamasının bağımsız video recall değeri de
değildir: girişler sağlayıcının yörüngeleri, araç eni varsayımı ve düzenli
2,5 FPS yaklaşımı kullanıldı. Olay zamanının nokta etiketi de ±2/±5 pencere
seçimine duyarlıdır.

Tekrar üretme: `.venv/bin/python scripts/evaluate_roco_conflict_sensitivity.py`.
Ayrıntılı 101 olay kaydı ve kaynak/kod SHA256 değerleri
`data/evaluation/roco_conflict_sensitivity.json` dosyasındadır. Ham ZIP
`data/raw/ROCO.zip` altındadır ve teslim ZIP'ine alınmaz.
