# CarRacing-v2 Üzerinde RL ile Otonom Sürüş — PPO vs SAC Tasarımı

## Amaç

Reinforcement learning kullanarak bir yapay zekaya araba kullanmayı öğretmek. Hedef, hem RL
temellerini pratikte görmek (öğrenme/portfolyo) hem de PPO ve SAC algoritmalarını aynı ortamda
kıyaslayan, rapor edilebilir bir deney üretmek (araştırma).

Deney formatı: tek ajan, en hızlı tur / pist üzerinde kalma odaklı, zaman içinde farklı
(prosedürel) pistlerde test edilerek genelleme kabiliyeti gözlemlenir.

## Ortam

- `gymnasium[box2d]` → `CarRacingContinuous-v2`.
- Gözlem: 96×96×3 piksel (top-down). Aksiyon: sürekli `[steer, gas, brake]`, her biri `[-1, 1]`
  aralığında (gas/brake pratikte `[0,1]`).
- Her `reset()` yeni bir prosedürel pist üretir — genelleme testi ortamın doğasında var, ayrı bir
  pist seti tasarlamaya gerek yok.
- Wrapper zinciri: grayscale, frame-stack (son N frame), reward/observation normalize, action
  clipping.

## Algoritmalar

- Stable-Baselines3: **PPO** ve **SAC**, ikisi de `CnnPolicy`.
- Aynı env wrapper fonksiyonu (`make_env`), aynı toplam timestep bütçesi, aynı eval protokolü —
  adil kıyas için.
- Donanım: lokal RTX 3060 (laptop). CNN policy'ler hafif; muhtemel darboğaz CPU tarafındaki
  paralel fizik simülasyonu (`SubprocVecEnv`), GPU değil.

## Proje Yapısı

```
ai_driving/
├── pyproject.toml          # uv ile bağımlılık yönetimi
├── configs/
│   ├── ppo.yaml            # hyperparametreler (lr, n_steps, batch_size...)
│   └── sac.yaml
├── src/ai_driving/
│   ├── env.py               # CarRacing wrapper factory (frame-stack, grayscale, normalize)
│   ├── train.py              # tek giriş noktası: --algo ppo|sac --config ...
│   ├── evaluate.py           # checkpoint yükle, N eval episode, metrik + video kaydet
│   └── callbacks.py          # eval callback, video-kayıt callback
├── models/                   # checkpoint çıktıları (gitignore)
├── videos/                   # rollout kayıtları (gitignore)
└── runs/                     # TensorBoard logları (gitignore)
```

- **`env.py`**: `make_env(seed)` → wrapped `CarRacingContinuous-v2`. PPO ve SAC bu fonksiyonu
  paylaşır.
- **`train.py`**: config'i okur, `SubprocVecEnv` ile N paralel env kurar, SB3 modelini eğitir,
  `EvalCallback` + `CheckpointCallback` bağlar.
- **`evaluate.py`**: iki algoritmanın son checkpoint'lerini aynı sabit eval-seed setinde koşturur,
  ortalama ödül/tur-tamamlama/std tablosunu üretir, en iyi rollout'u video olarak kaydeder.

## Data Flow

**Eğitim:** `config.yaml` → `train.py` paralel `SubprocVecEnv` kurar → ajan aksiyon üretir → env
fizik adımı + ödül → SB3 rollout buffer → periyodik `EvalCallback` sabit seed'li eval env'de
politika değerlendirir, en iyi model `models/{algo}/best_model.zip` olarak kaydedilir →
TensorBoard'a `ep_rew_mean`, `ep_len_mean`, eval reward yazılır.

**Değerlendirme:** `evaluate.py` iki `best_model.zip`'i yükler → aynı N eval-seed'inde koşturur →
CSV/JSON'a (episode reward, tur tamamlandı mı, adım sayısı) yazar → `matplotlib` ile PPO vs SAC
learning-curve ve bar-chart karşılaştırması üretir.

## Hata Yönetimi

Araştırma scripti olduğu için minimal tutulur:

- `train.py` GPU varlığını kontrol eder, yoksa uyarı basıp CPU'ya düşer (crash etmez).
- Checkpoint kaydı SB3'ün kendi `CheckpointCallback`'i ile (zaten atomik/güvenli).
- `evaluate.py` checkpoint bulunamazsa net hata mesajıyla erken çıkar — sessizce yanlış sonuç
  üretmez.
- Box2D'nin bilinen ara sıra oluşan render/physics glitch'leri için özel try/except eklenmez;
  SB3 + Gymnasium zaten stabil.

## Test Planı

CLAUDE.md kuralına göre yalnızca kritik mantık test edilir:

- `test_env.py`: `make_env()` çıktısının observation/action space şeklini ve normalize edilmiş
  değer aralığını doğrulayan birkaç küçük unit test.
- `train.py` / `evaluate.py` için ayrı unit test yok — bunlar entegrasyon scriptleri; doğrulama
  kısa bir smoke run (birkaç bin timestep, crash etmiyor mu) ile yapılır.

## Kapsam Dışı (YAGNI)

- Çoklu ajan / self-play yarış.
- 3D motor entegrasyonu (Unity, Godot, CARLA, AirSim).
- Sim-to-real transfer.
- Weights & Biases gibi bulut deney takibi (TensorBoard yeterli, lokal).
