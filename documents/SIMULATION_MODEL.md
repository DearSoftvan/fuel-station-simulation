# Akaryakıt istasyonu DES — temel model

## Çalıştırma
Proje kökünde, önceki stochastic-update paketi ve model_parameters.json mevcutken:
- python -m unittest discover -s tests -v
- python main.py
- python -m experiments.capacity_analysis --replications 30

Python standart kütüphanesindeki heapq olay takvimi kullanılır; yeni paket kurulumu gerekmez.
NumPy, Pandas ve SciPy önceki aşamadan kullanılmaktadır.

## Girdiler
model_parameters.json önceki veri analizinden gelir: Lognormal geliş, Gamma benzin/dizel vekili
(4042 hariç), ampirik LPG ve Gamma kasa. LPG bağımsız ampirik örnekleme ile
üretilir; gözlenen seri bağımlılığı korunmaz. Süreler saniye olarak yorumlanır.
station_config.json içindeki kaynak sayıları, oranlar ve üçgensel süreler
deneysel/varsayımsaldır, gerçek istasyon ölçümleri değildir. Benzin serisi dizel için
vekil kabul edilir; ayrı dizel gözlemi yoktur. Elektrikli araçlar, motosiklet sınıfı,
POS hataları, molalar, vazgeçme ve günlük yoğunluk profili temel deneyde yoktur.

## İşleyiş
1. Araç uygun yakıt pozisyonu için FIFO kuyruğuna girer.
2. Pompa tahsisi sonrası personel bekler; personel başlatma süresince tutulur.
3. Benzin/dizelde personel serbest bırakılır; akış tamamlanınca bitirme için
   personel yeniden talep edilir. LPG'de personel bütün dolum boyunca tutulur.
4. Ölçülen toplam hizmet süresi T = setup + flow + finish kabul edilmiştir;
   kurulum ve bitirme süreleri toplam T'nin içinde olup ikinci kez eklenmez.
   Setup+finish > 0.9*T ise ikisi orantılı küçültülür; bu varsayımsal kural
   akış süresini pozitif tutar. Personeli yeniden bekleme T'ye ek gecikmedir.
5. Kasa yolunda yürüyüş süresinin yarısı gidiş, yarısı dönüş kabul edilir.
   Kasada ayrı kaynak; POS'ta ortak personel havuzu kullanılır. Pompa ödeme
   ve çıkış hazırlığı boyunca tutulur.
6. Araç ayrıldığında pompa bırakılır. Yeni girişler süre sonunda durur;
   mevcut araçlar tamamlanana kadar olay takvimi çalışır.
   Başlangıç boş sistemdir; 3 saatlik pencere, gözlem süresinin birebir
   doğrulanması değil, referans kapasite deneyidir.

## Ölçümler
W_pump = pump_entry - arrival
W_setup = setup_start - setup_request
W_finish = finish_start - finish_request
W_pay = payment_start - payment_request
W_total = W_pump + W_setup + W_finish + W_pay
T_system = exit - arrival
T_pump = exit - pump_entry
Kullanım = integral(busy(t), 0..H) / (capacity*H)
Ortalama kuyruk = integral(queue_length(t), 0..H) / H
Throughput = completed_in_window*3600/H

Bekleme ve toplam süre özetleri giriş penceresindeki TÜM araçlar için,
kapanış sonrasında tamamlananlar dahil hesaplanır. Kullanım, kuyruk ve throughput
yalnızca H süresinde hesaplanır. POS beklemesi personel beklemesine dahildir.
mean_cashier_wait tüm araçlar üzerinden, mean_cashier_wait_conditional sadece
kasa kullananlar üzerinden hesaplanır. Bu bir ampirik doğrulama değil,
varsayım tabanlı kapasite karşılaştırmasıdır.

## Rastgele sayılar
LCG 32 bit deterministik üreteç. Her araç adayına dallardan bağımsız sabit
11 uniform sayı kullanılır. Tekrar başına 1.000.000 adımlık ayrık LCG segmenti
ayrılır; aynı tekrar numarası tüm kapasite senaryolarında aynı girdiyi sağlar
(CRN). Sonuç güven aralıklarının yaklaşık olduğu, segmentlerin istatistiksel
bağımsızlığının matematiksel olarak ispatlanmadığı belirtilmelidir.

## Elle doğrulama örneği
Araç t=0, başlatma=2, akış=5, bitirme=3, kasaya toplam yürüyüş=2,
kasa=4, çıkış=1; kuyruk yok. Zamanlar: başlatma 0, akış 2, akış sonu 7,
bitirme sonu 10, kasa başlama 11, kasa bitiş 15, ayrılma 17.
Pompa kullanım süresi 17, personel 5, kasa 4 saniye.
Bu örnek tests/test_station.py içinde otomatik doğrulanır.

## Çıktılar
results/simulation: vehicle_table.csv, event_log.csv, metrics.json, run_config.json.
results/capacity: replications.csv, summary.csv, paired_differences.csv.
30 tekrarda 8 senaryo = 240 çalışma. Her metrik için tekrar ortalaması ve
yaklaşık %95 t güven aralığı; referansa göre eşleştirilmiş fark aralıkları.
