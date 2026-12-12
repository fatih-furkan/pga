# Sensör Yerleştirme: sonuçlar

Bu bölüm, paralel GA projesine eklenen Sensör Yerleştirme (Sensor Placement) problemini raporlar. Problem, ortak GA motoru, HTTP worker'lar ve benchmark koşucusu üzerinde, bunlarda hiçbir değişiklik yapılmadan çalışır. Tüm sayılar tek bir localhost benchmark'ından, `20261210T162543Z-698c9c30` deneyinden alınmıştır. Tabloların ve grafiklerin kopyaları [`sensor_placement_results/`](sensor_placement_results/) klasöründedir. Gerçekleştirim ayrıntıları [problem rehberinde](sensor_placement.md) yer alır. Raporun İngilizce sürümü: [sensor_placement_report.md](sensor_placement_report.md).

## 1. Problem

Amaç, yarıçapı r olan K adet dairesel sensörü W × H boyutlu bir dikdörtgene yerleştirerek kapsanan alanı en üst düzeye çıkarmaktır. Alan, hücre merkezlerinde bulunan n × n örnek noktadan oluşan düzenli bir grid ile yaklaşıklanır; n, grid çözünürlüğüdür. Fitness, en az bir sensöre uzaklığı r veya daha az olan örnek noktaların oranıdır. Birden fazla sensörün kapsadığı nokta bir kez sayılır. Fitness deterministiktir, [0, 1] aralığındadır ve en büyüklenir. Sonuçlarda yüzde olarak kapsama şeklinde gösterilir.

Bir kromozom, dikdörtgenin içinde kalan K adet `[x, y]` koordinat listesidir. Başlangıçta koordinatlar düzgün dağılımla çekilir. Crossover sensör düzeyinde uniform'dur: her sensör yuvası, iki ebeveynden birinin o yuvadaki sensörünü kopyalar. Mutasyon, her sensörü ayarlanan olasılıkla, her eksende standart sapması `mutation_step` olan bir Gauss kaydırmasıyla hareket ettirir. Ardından koordinatlar dikdörtgenin sınırlarına kırpılır. İki operatör de K'yı değiştirmez ve her çocuk dikdörtgenin içinde kalır.

## 2. Doğrulama

`tests/test_sensor_placement.py` dosyasında 40 test vardır. TSP ve Feature Selection testleriyle birlikte projenin tüm test takımı geçmektedir (99 test). Testlerin kapsadığı durumlar:

- **Elle hesaplanmış kapsama:** 4 × 4 grid üzerinde. Tam çember üzerindeki noktalar, hiçbir noktaya ulaşamayan küçük bir yarıçap ve tam kapsama durumları dahildir.
- **Örtüşme:** İki özdeş sensör, iki ayrık sensör ve her birinin 5 noktasından 2'sini paylaşan iki sensör (sonuç 16 noktadan 10 değil, 8 nokta).
- **Sınır durumları:** Köşe ve kenarlardaki sensörler geçerlidir; dikdörtgenin dışında kalan kapsama dikkate alınmaz. Geçersiz kromozomlar reddedilir: yanlış sensör sayısı, yanlış biçim, tuple, sınır dışı, NaN, sonsuz, boolean ve metin değerler.
- **Gerçekleştirim kontrolü:** NumPy ile vektörleştirilmiş kapsama hesabı, saf Python ile yazılmış referans hesapla aynı sonucu verir. Bellek bölümlemesi grid'i 7 nokta–sensör çiftlik bloklara ayırdığında da sonuç aynıdır.
- **Operatörler:** Seed'den deterministik başlangıç. Crossover ve mutasyondan sonra sensör sayısı ve sınırlar korunur; kırpmayı zorlayan 1000'lik bir adımla da. Ebeveynler ve çocuklar birbirinden bağımsızdır.
- **Tüm modlar:** Standard GA, Fast–Slow ve Island Model eşit değerlendirme sayısı ve aynı başlangıç popülasyonu ile çalışır. Fast–Slow ve Island, iki gerçek localhost HTTP worker süreci üzerinde de çalıştırılır. Son popülasyonları, en iyi kromozomları ve değerlendirme sayıları, aynı seed ile yapılan sıralı koşularla birebir aynıdır.

Aşağıdaki benchmark'ta 40 sıralı–dağıtık çiftin tamamı (2 model × 4 durum × 5 seed) aynı en iyi kromozomu ve fitness değerini üretti. 100 koşunun her biri tam olarak 2380 fitness değerlendirmesi yaptı.

## 3. Deney düzeni

| Ayar | Değer |
|---|---|
| Alan, sensör sayısı, yarıçap | 100 × 100, K = 20, r = 12 |
| Mutasyon adımı | 5 koordinat birimi |
| Grid çözünürlükleri (durumlar) | Eksen başına 10, 25, 50 ve 100 örnek |
| Popülasyon, turnuva, crossover | 40, 3, 0.9 |
| Mutasyon oranı (sensör başına) | Standard 0.1, hızlı 0.3, yavaş 0.02 |
| Nesiller | Fast–Slow ve Island: 5 iç × 6 dış. Standard: 60 |
| Island göçü | Her değişimde 1 birey |
| Koşu başına bütçe | 40 + 60 × 39 = 2380 fitness değerlendirmesi |
| Seed'ler | 42, 43, 44, 45, 46 |
| Modlar | standard, sequential-fast-slow, distributed-fast-slow, sequential-island, distributed-island |
| Makine | Windows 11, Intel 8 mantıksal CPU, Python 3.13.7, NumPy 2.3.5 |
| Worker'lar | 127.0.0.1 üzerinde iki uvicorn süreci, deneyden hemen önce yeniden başlatıldı |

Aynı seed içinde her mod, aynı değerlendirilmiş başlangıç popülasyonundan başlar. GA parametreleri projenin TSP için hazırladığı varsayılan değerlerdir ve bu problem için ayarlanmamıştır. Konfigürasyon dosyası: [`configs/sensor-placement/benchmark.json`](../configs/sensor-placement/benchmark.json).

**Ortak referans grid.** 10 × 10 grid ile 100 × 100 grid'de ölçülen kapsama, aynı alanı farklı hassasiyetle tahmin eder; bu yüzden ham değerler karşılaştırılamaz. Bu nedenle `problems/sensor_placement_analysis.py`, her koşunun başlangıçtaki ve sondaki en iyi yerleşimini ortak bir 400 × 400 grid üzerinde yeniden ölçer. Bu ölçüme aşağıda *referans kapsama* denir. *Grid kapsaması* ise GA'nın optimize ettiği değerdir.

Yarıçapı 12 olan yirmi ayrık daire alanın en fazla 20π · 12² / 100² = **%90.48**'ini kapsayabilir. Gerçek yerleşimlerde daireler örtüştüğü ya da dikdörtgenin dışına taştığı için bu gevşek bir üst sınırdır.

## 4. Sonuçlar

### 4.1 Kapsama ve grid çözünürlüğü

Değerler beş seed üzerinden ortalama ± örneklem standart sapmasıdır. Her modelin sıralı ve dağıtık sürümleri aynı kapsamayı verdiği için her model bir kez gösterilmiştir.

| Grid | Model | Grid kapsaması (%) | Referans kapsama (%) | Grid − referans (puan) |
|---|---|---|---|---|
| 10 × 10 | Standard | 92.20 ± 0.84 | 75.85 ± 1.04 | +16.35 ± 0.85 |
| | Fast–Slow | 88.00 ± 2.74 | 74.84 ± 1.56 | +13.16 ± 2.72 |
| | Island | 86.20 ± 2.39 | 73.97 ± 2.24 | +12.23 ± 0.80 |
| 25 × 25 | Standard | 82.72 ± 1.10 | 80.34 ± 1.38 | +2.38 ± 0.45 |
| | Fast–Slow | 80.77 ± 1.01 | 79.11 ± 0.69 | +1.66 ± 0.76 |
| | Island | 79.74 ± 0.64 | 77.86 ± 0.77 | +1.89 ± 0.29 |
| 50 × 50 | Standard | 81.86 ± 0.50 | 81.40 ± 0.49 | +0.46 ± 0.16 |
| | Fast–Slow | 78.31 ± 0.41 | 78.03 ± 0.36 | +0.28 ± 0.22 |
| | Island | 78.13 ± 1.65 | 77.73 ± 1.52 | +0.40 ± 0.33 |
| 100 × 100 | Standard | 81.61 ± 0.45 | 81.53 ± 0.44 | +0.08 ± 0.07 |
| | Fast–Slow | 79.33 ± 0.89 | 79.22 ± 0.89 | +0.11 ± 0.08 |
| | Island | 77.88 ± 1.46 | 77.82 ± 1.49 | +0.06 ± 0.07 |

Başlangıçtaki en iyi yerleşimlerin referans kapsaması %62.3–63.0 idi. GA bunu 11.6–18.5 yüzde puan artırdı.

![Grid çözünürlüğüne göre referans kapsama](sensor_placement_results/reference_coverage.png)

![Grid çözünürlüğüne göre grid tahmin hatası](sensor_placement_results/estimate_error.png)

**Kaba grid aşırı uyum (overfitting) yapıyor.** 10 × 10 grid'de beş Standard koşusunun hepsi %91–93 grid kapsaması bildirdi; bu, %90.48'lik fiziksel sınırın üstündedir. 100 örnek noktanın her biri 10 × 10'luk bir hücreyi temsil eder. GA, örnek noktalara değip aralarındaki boşlukları kapsamadan bırakmayı öğrenir. Aynı yerleşimler gerçek alanın yalnızca %74–76'sını kapsar. Aşağıdaki şekil seed 42 ile yapılan Standard koşusunu gösterir: kendi grid'inde %93.0 bildirir, referans grid'de ise %75.8 kapsar.

![10 × 10 grid'de optimize edilen başlangıç ve son yerleşim](sensor_placement_results/placement_grid10_standard.png)

Grid inceldikçe hata hızla küçülür: 25 × 25'te yaklaşık +2 puan, 50 × 50'de +0.3 ile +0.5 puan, 100 × 100'de yaklaşık +0.1 puan. Referans kapsama, eksen başına 10'dan 25 örneğe geçerken yaklaşık 4 puan artar. 25'ten sonra model ortalamaları en fazla 1.2 puan değişir ve her zaman yukarı yönde değildir: Fast–Slow, 50 × 50'de 25 × 25'e göre 1.1 puan düşüktür. Karşılaştırma için, 50 × 50 grid'de optimize edilen bir yerleşimin (Standard, seed 43) grid kapsaması %82.6, referans kapsaması %82.1'dir. Daireleri az örtüşmeyle ve dikdörtgen dışına az taşarak yayılmıştır:

![50 × 50 grid'de optimize edilen başlangıç ve son yerleşim](sensor_placement_results/placement_grid50_standard.png)

### 4.2 Algoritma karşılaştırması

Aynı bütçe, aynı başlangıç popülasyonları ve ayarlanmamış varsayılan parametrelerle Standard GA her çözünürlükte en yüksek referans kapsamaya ulaştı. Fast–Slow ikinci, Island üçüncü oldu:

- **Standard ve Fast–Slow:** Standard 1.0–3.4 puan öndeydi. Fast–Slow'u 50 × 50 ve 100 × 100'de 5 seed'in 5'inde, 25 × 25'te 5'in 4'ünde ve 10 × 10'da 5'in 3'ünde geçti.
- **Fast–Slow ve Island:** Fast–Slow, 25 × 25 ve daha ince grid'lerde Island'ı 5 seed'in 4 veya 5'inde geçti. 10 × 10'da ise yalnızca 5'in 2'sinde kazandı.

Beş seed ile bunlar, modeller hakkında genel iddialar değil, bu konfigürasyona ait gözlemlerdir.

Olası bir açıklama, mutasyonun sensör başına uygulanmasıdır. Hızlı kol her çocukta ortalama 20 sensörden 6'sını hareket ettirir; bu da iyi yerleşimleri bozabilir. Yavaş kol ise çocuk başına yalnızca 0.4 sensör hareket ettirir. Bu açıklama test edilmedi; doğrulamak için mutasyon oranı taraması gerekir.

### 4.3 Yakınsama

![Fitness değerlendirmelerine göre ortalama en iyi grid kapsaması](sensor_placement_results/convergence.png)

Eğriler, beş seed üzerinden ortalama en iyi grid kapsamasını gösterir. Dağıtık modlar, sıralı sürümlerinin renginde kesikli çizgiyle çizilmiştir ve onlarla tam olarak çakışır. Fast–Slow ve Island geçmişi her dış turda bir kez kaydettiği için eğrileri altı parçadan oluşur.

Standard GA her çözünürlükte ilk 500 değerlendirmede en hızlı yükselir ve önde kalır. 2380 değerlendirmede hiçbir model yakınsamamıştır. 60 koşunun 39'unda en iyi fitness, toplam kazancının %99'una ancak son kayıtlı noktada ulaştı. Standard GA'da bunun için gereken değerlendirme sayısının medyanı, çözünürlüğe bağlı olarak 1990–2263 idi. Fast–Slow ve Island her dış turda bir nokta kaydeder (her 390 değerlendirmede bir); bu yüzden 2380'lik medyanları yalnızca son turda hâlâ iyileştiklerini gösterir. Daha büyük bir bütçe muhtemelen tüm modellerde kapsamayı artırırdı.

### 4.4 Çalışma süresi ve dağıtık hızlanma

| Grid | Standard (s) | Fast–Slow sıralı → dağıtık (s) | Hızlanma | Island sıralı → dağıtık (s) | Hızlanma |
|---|---|---|---|---|---|
| 10 × 10 | 0.34 ± 0.02 | 0.35 → 0.27 | 1.30 ± 0.09 | 0.36 → 0.31 | 1.21 ± 0.24 |
| 25 × 25 | 0.63 ± 0.02 | 0.67 → 0.45 | 1.49 ± 0.09 | 0.69 → 0.43 | 1.60 ± 0.10 |
| 50 × 50 | 2.30 ± 0.64 | 2.18 → 1.51 | 1.44 ± 0.24 | 2.07 → 1.55 | 1.34 ± 0.26 |
| 100 × 100 | 9.76 ± 0.51 | 9.84 → 5.62 | 1.75 ± 0.09 | 9.89 → 5.53 | 1.79 ± 0.15 |

Hızlanma, aynı model ve seed için sıralı sürenin dağıtık süreye oranıdır. İki worker ile ideal değer 2'dir.

![Grid çözünürlüğüne göre çalışma süresi](sensor_placement_results/execution_time.png)

Bir değerlendirmenin maliyeti n² · K ile büyür. Değerlendirme sayısı aynı olduğu halde 100 × 100'deki koşular 10 × 10'dakilerden yaklaşık 29 kat uzun sürdü. Değerlendirmeler pahalılaştıkça dağıtık çalışmanın getirisi artar:

- **Tur başına sabit ek yük:** Tur süresinden yavaş worker'ın hesaplama süresi çıkarıldığında kalan süre, her çözünürlükte yaklaşık 13–18 ms'de kaldı. Grid değil, yalnızca konfigürasyon ve 40 kromozom gönderildiği için her istek ve her yanıt yaklaşık 31 KB taşıdı.
- **Küçük grid'ler:** 10 × 10'da bir turun hesaplaması yaklaşık 30 ms sürdü; bu yüzden sabit ek yük bunun büyük bir kısmını oluşturur.
- **Büyük grid'ler:** 100 × 100'de hesaplama tur başına yaklaşık 890 ms sürdü ve hızlanma 1.75–1.79'a ulaştı.
- **2'ye kalan fark:** Master, 40 bireylik başlangıç popülasyonunu yerelde değerlendirir; ayrıca iki kolun hesaplama süreleri farklıdır. Kollar arasındaki ortalama dengesizlik tur başına 2–11 ms idi.

Tek bir koşu için Standard GA'nın süresi, eşit değerlendirme bütçesinden beklendiği gibi sıralı Fast–Slow süresine yakındır.

## 5. Sonuçlar

- Problem beş çalışma modunun hepsiyle bütünleşir. Dağıtık sonuçlar, ölçülen değerlendirme bütçesiyle, seed bazında sıralı sonuçlarla birebir aynıdır.
- Grid çözünürlüğü doğruluk ile süre arasında bir dengedir. 10 × 10 grid ucuzdur ama yanıltıcıdır: GA seyrek örnekleri istismar eder ve kapsamayı 12–16 puan fazla gösterir. 25 × 25 grid, 100 × 100 grid'de bulunan ortalama referans kapsamaya 1.2 puan yakınlıkta yerleşimler verir ve çalışma süresi 1/15'idir. Bu konfigürasyon için eksen başına 25–50 örnek mantıklı bir seçimdir.
- Ayarlanmamış varsayılan parametreler ve 2380 değerlendirme ile en iyi yerleşimleri Standard GA buldu; Fast–Slow ve Island Model'in önünde kaldı.
- Dağıtık Fast–Slow ve Island, tek değerlendirme pahalı olduğunda (100 × 100 grid) localhost üzerinde 1.75–1.79× hızlanmaya ulaşır. Ucuz değerlendirmelerde, tur başına sabit ek yük baskın olduğu için kazanç daha küçüktür.

## 6. Sınırlamalar

- Tüm ölçümler tek bir makinede, worker'lar localhost üzerindeyken alındı. Fiziksel LAN deneyi henüz yapılmadı ve ayrı bir deney koşulu olarak raporlanmalıdır.
- Koşularda Python 3.13.7 kullanıldı; proje ise Python 3.12'yi belgelemektedir.
- Beş seed ve tek bir problem konfigürasyonu kullanıldı. GA parametreleri TSP'nin varsayılan değerleridir, bu problem için ayarlanmamıştır.
- Koşular bütçe içinde yakınsamadı; daha fazla değerlendirmeyle sıralama değişebilir.
- Worker'ların problem önbellekleri, her durumun ilk isteğinden sonra sıcak kaldı.

## Yeniden üretme

İki worker başlatın, ardından depo kök dizininden benchmark'ı ve analizi çalıştırın:

```console
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8001
python -m uvicorn distributed.worker:app --host 127.0.0.1 --port 8002
python main.py benchmark --problem sensor-placement --config configs/sensor-placement/benchmark.json --workers http://127.0.0.1:8001 http://127.0.0.1:8002 --timeout 120 --algorithms standard sequential-fast-slow distributed-fast-slow sequential-island distributed-island
python -m problems.sensor_placement_analysis results/sensor-placement/<experiment-id>
```
