# İHA Dogfight Simülasyonu

## RL/PPO Tabanlı Kırmızı İHA ve FSM Tabanlı Kaçış Yapan Mavi İHA

Bu proje, Python üzerinde geliştirilmiş bir **İHA İt Dalaşı simülasyonu prototipidir**. Amaç, iki sabit kanatlı İHA'nın basitleştirilmiş bir 3B ortamda karşılıklı hava muharebesi davranışı sergilemesini sağlamaktır.

Projede kırmızı İHA, **Pekiştirmeli Öğrenme (Reinforcement Learning / PPO)** ile eğitilmiş bir yapay zekâ ajanı tarafından kontrol edilir. Mavi İHA ise **Sonlu Durum Makinesi (Finite State Machine / FSM)** tabanlı kaçış manevraları uygulayan bir rakip olarak tasarlanmıştır.

Bu çalışma tam aerodinamik veya askeri seviyede gerçekçi bir uçuş simülatörü değildir. Daha çok; pekiştirmeli öğrenme, davranış tasarımı, gerçek zamanlı simülasyon ve görselleştirme konularını bir araya getiren deneysel bir prototiptir.

---

## Proje Özeti

Simülasyonda iki İHA bulunmaktadır:

### Kırmızı İHA

Kırmızı İHA, PPO tabanlı pekiştirmeli öğrenme modeliyle yaklaşık **6 milyon timestep** boyunca eğitilmiştir.

Kırmızı İHA'nın amacı:

* Mavi İHA'yı takip etmek
* Uygun kuyruk pozisyonuna girmek
* Hedefe hizalanmak
* İrtifa farkını azaltmak
* Füze kilidi için gerekli şartları belirli süre boyunca korumaktır

Kırmızı İHA hazır bir takip algoritmasıyla doğrudan yönlendirilmez. Eğitim sürecinde öğrendiği politika üzerinden, anlık gözlem verilerine göre kendi aksiyonlarını üretir.

### Mavi İHA

Mavi İHA, FSM tabanlı kaçış pilotu olarak çalışır.

Kullanılan bazı kaçış davranışları:

* Cruise
* Break turn
* Scissors
* Split-S
* High-G turn
* Vertical climb
* Vertical dive
* Drag enemy
* Last-ditch escape

Mavi İHA'nın amacı kırmızı İHA'nın kuyruk pozisyonuna girmesini, hedefe hizalanmasını ve füze kilidi almasını zorlaştırmaktır.

---

## Kullanılan Teknolojiler

* Python
* PyBullet
* NumPy
* OpenCV
* Gymnasium
* Stable-Baselines3
* PPO
* PyTorch

---

## Temel Özellikler

* PyBullet tabanlı 3B simülasyon ortamı
* PPO ile eğitilmiş kırmızı İHA ajanı
* FSM tabanlı kaçış manevraları yapan mavi İHA
* Mesafe, kuyruk pozisyonu, nişan hizası ve irtifa uyumuna dayalı füze kilit sistemi
* OpenCV ile burun kamerası ve HUD arayüzü
* Eğitim ve test ortamı arasında senkronize edilmiş hareket modeli
* Ayarlanabilir mavi İHA zorluk seviyesi

---

## Proje Yapısı

```text
uav_dogfight/
├── test_dual_rl.py
├── dogfight_env_fsm.py
├── train_red_fsm.py
├── world.py
│
├── model/
│   ├── kty.obj
│   └── kty.mtl
│
└── models/
    ├── ppo_red_fsm_v1_final.zip
    └── red_fsm_vecnormalize.pkl
```

### Dosya Açıklamaları

| Dosya                             | Açıklama                                                                                                    |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `test_dual_rl.py`                 | Ana simülasyon dosyası. Kırmızı PPO modeli ve mavi FSM pilotu burada çalıştırılır.                          |
| `dogfight_env_fsm.py`             | PPO eğitimi için kullanılan Gymnasium tabanlı özel ortam. FSM pilot ve gözlem hesaplamaları burada bulunur. |
| `train_red_fsm.py`                | Kırmızı İHA PPO modelini eğitmek için kullanılan script.                                                    |
| `world.py`                        | PyBullet simülasyon dünyasını, pist ve çevre objelerini oluşturur.                                          |
| `models/ppo_red_fsm_v1_final.zip` | Eğitilmiş kırmızı İHA PPO modeli.                                                                           |
| `models/red_fsm_vecnormalize.pkl` | PPO modelinin gözlem normalizasyon dosyası.                                                                 |
| `model/kty.obj`                   | İHA 3B modeli.                                                                                              |

---

## Kurulum

Öncelikle sanal ortam oluşturulması önerilir:

```bash
python3 -m venv rl_env
source rl_env/bin/activate
```

Gerekli paketleri yüklemek için:

```bash
pip install -r requirements.txt
```

Örnek `requirements.txt`:

```text
numpy
pybullet
opencv-python
gymnasium
stable-baselines3
torch
tqdm
rich
```

---

## Simülasyonu Çalıştırma

Varsayılan simülasyonu başlatmak için:

```bash
python test_dual_rl.py
```

Daha zor mavi İHA davranışı için:

```bash
python test_dual_rl.py --difficulty 1.15
```

Burun kamerası olmadan yalnızca PyBullet penceresiyle çalıştırmak için:

```bash
python test_dual_rl.py --no-nose-cam
```

---

## Model Eğitimi

Kırmızı İHA modeli `train_red_fsm.py` dosyası ile eğitilebilir.

Örnek eğitim komutu:

```bash
python train_red_fsm.py --steps 1500000 --n-envs 8 --difficulty 0.75 --device cuda:0
```

Devam eğitimi için:

```bash
python train_red_fsm.py \
  --steps 2500000 \
  --n-envs 8 \
  --difficulty 1.0 \
  --resume models/ppo_red_fsm_v1_final.zip \
  --resume-norm models/red_fsm_vecnormalize.pkl \
  --device cuda:0
```

Not: PPO, MLP tabanlı policy ile çalıştığı için GPU kullanımı her zaman yüksek olmayabilir. Simülasyon ve ortam adımları çoğunlukla CPU tarafında çalışır.

---

## Gözlem ve Karar Mekanizması

Kırmızı İHA'nın PPO modeli, 26 boyutlu bir gözlem vektörü üzerinden karar verir. Bu gözlem vektöründe temel olarak şu bilgiler yer alır:

* Kırmızı ve mavi İHA arasındaki göreli konum
* Mesafe
* Heading bilgileri
* Hız farkı
* Bearing error
* Tail score
* Aim score
* Altitude alignment
* Closing rate
* Lock quality
* Lock timer bilgisi

Kırmızı İHA bu gözlemlerden yola çıkarak şu aksiyonları üretir:

```text
throttle
turn
climb
```

Mavi İHA ise FSM tabanlı olarak mevcut duruma göre farklı kaçış durumlarına geçer.

---

## Füze Kilit Mantığı

Füze kilidi yalnızca mesafeye bağlı değildir. Kilit sistemi birkaç şartı birlikte değerlendirir:

* Mesafe
* Kuyruk pozisyonu
* Nişan hizası
* İrtifa uyumu
* Belirli süre boyunca kilidin korunması

Bu sayede kırmızı İHA'nın yalnızca hedefe yaklaşması yeterli olmaz; uygun pozisyonu koruması da gerekir.

---

## Sınırlamalar

Bu proje bir prototiptir ve bazı bilinçli sadeleştirmeler içerir:

* Tam aerodinamik uçuş modeli kullanılmamaktadır.
* Lift, drag, stall, G-limit ve gerçek uçuş fiziği detaylı olarak modellenmemiştir.
* Füze sistemi basitleştirilmiş bir takip ve çarpışma mantığına sahiptir.
* Simülasyon davranışsal ve görsel bir prototip olarak tasarlanmıştır.
* Askeri veya operasyonel gerçekçilik iddiası yoktur.

Bu sınırlamalara rağmen proje; RL tabanlı takip davranışı, FSM tabanlı kaçış manevraları ve gerçek zamanlı 3B simülasyon yapısını bir araya getiren uygulanabilir bir deneysel çalışma sunmaktadır.

---

## Gelecek Geliştirmeler

İlerleyen aşamalarda proje daha gelişmiş fizik tabanlı simülasyon ortamlarına taşınabilir.

Planlanan geliştirme yönleri:

* NVIDIA Isaac Sim gibi daha gelişmiş simülasyon platformlarının incelenmesi
* Daha gerçekçi sensör, çevre ve fizik modellemeleri
* Çok ajanlı pekiştirmeli öğrenme yapısına geçiş
* Birden fazla İHA'nın aynı anda karar verdiği Multi-Agent RL senaryoları
* Performans değerlendirme metrikleri ve karşılaştırmalı analizler
* Daha modüler ve sürdürülebilir kod mimarisi

---

## Not

Bu proje öğrenme, deneme ve prototipleme amacıyla geliştirilmiştir. Ana hedef, gerçekçi bir askeri simülasyon üretmekten ziyade; pekiştirmeli öğrenme, FSM davranış tasarımı ve gerçek zamanlı simülasyon mantığını birlikte uygulamaktır.

