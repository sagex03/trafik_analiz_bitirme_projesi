# Trafik Analiz Projesi Günlüğü

Bu günlükte her tamamlanan küçük adımı, alınan kararları ve projenin yaklaşık ilerlemesini kaydedeceğiz. Yüzde, planlanan iş parçalarının ağırlığına göre yaklaşık bir değerdir; her adımda güncellenecektir.

## Proje hedefi

Trafik videosundaki araçları ve yayaları tespit edip takip etmek; sayım, yön, yoğunluk ve risk analizlerini bir web arayüzünde raporlamak.

## İş parçaları

| Parça | İçerik | Ağırlık | Durum |
|---|---|---:|---|
| 0 | Bilgisayarı ve proje klasörünü tanıma | %5 | Tamamlandı |
| 1 | Gereksinimleri netleştirme ve örnek videoyu seçme | %10 | Başlamadı |
| 2 | Python proje iskeleti ve video açma | %10 | Başlamadı |
| 3 | İlk nesne tespiti | %15 | Başlamadı |
| 4 | Nesneleri video boyunca takip etme | %15 | Başlamadı |
| 5 | Sayım, yön ve yoğunluk analizi | %15 | Başlamadı |
| 6 | Riskli olayları ve risk puanını hesaplama | %15 | Başlamadı |
| 7 | Web arayüzü ve analiz raporu | %10 | Başlamadı |
| 8 | Ölçüm, karşılaştırma ve son düzenlemeler | %5 | Başlamadı |

## İlerleme

**Genel ilerleme: yaklaşık %5** (Parça 0 tamamlandı.)

### 2026-11-27 — Parça 0: İlk ortam kontrolü

- Proje klasörü kontrol edildi. Kaynak kod veya proje belgesi henüz bulunmuyor.
- Python 3.12.3 kurulu.
- `.venv` adlı sanal ortam zaten mevcut; yeniden oluşturulmadı.
- Sanal ortamda yalnızca `pip 24.0` var; YOLO, OpenCV, PyTorch ve arayüz paketleri henüz kurulu değil.
- Klasör şu anda Git deposu değil.
- Bu adımda bilgisayara yeni bir paket kurulmadı.
- Sonraki küçük adım: proje için kullanılacak örnek video/veri kaynağını ve ilk hedefi belirlemek; ardından var olan ortamı yeniden kontrol ederek yalnızca gereken araçlara karar vermek.

### 2026-11-27 — Git hazırlığı

- Yerel Git deposu başlatıldı.
- `.venv/` gibi makineye özel ortam dosyalarını kaynak kodla karıştırmamak için `.gitignore` eklendi.
- GitHub CLI (`gh`) bilgisayarda mevcut; ancak kayıtlı GitHub oturumunun belirteci geçersiz. Bu yüzden henüz uzak GitHub deposu bağlanmadı.
- Sonraki küçük adım: örnek trafik videosu/veri kaynağını seçmek. GitHub bağlantısını, kullanıcı kendi hesabında oturum açtıktan sonra kuracağız.

## Çalışma kuralları

1. Her işi küçük ve anlaşılır parçalara böleceğiz.
2. Bir parça tamamlanınca bu günlüğe ne yaptığımızı ve yeni ilerleme yüzdesini ekleyeceğiz.
3. Herhangi bir yazılım kurmadan önce kurulu olup olmadığını kontrol edeceğiz.
4. Yeni bir kavram çıktığında önce ne işe yaradığını açıklayacağım, sonra adım adım uygulayacağız.
