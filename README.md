# 2d-vehicle-simulator-with-ml

Autorskie środowisko 2D (dynamiczny model rowerowy, strefy o różnej przyczepności, percepcja przez raycasting,
interfejs Gymnasium) oraz trening sterowników neuronowych metodami **NEAT** i **PPO**.

## Instalacja

```bash
pip install -r requirements.txt
```

Wszystkie polecenia uruchamiamy z katalogu głównego repozytorium.

## Trening i podgląd

| Co | Polecenie |
|---|---|
| Walidacja środowiska + benchmark | `python -m simulation.envs.test_env` |
| Trening NEAT | `python -m simulation.train_neat --gens 50` |
| Podgląd najlepszego genomu NEAT | `python -m simulation.train_neat --play` |
| Trening PPO | `python -m simulation.train_ppo --steps 1000000` |
| Podgląd najlepszego modelu PPO | `python -m simulation.train_ppo --play` |
| Wykresy PPO (opcjonalnie) | `tensorboard --logdir models/ppo_track_02/tb` |

Przydatne opcje:

* NEAT: `--render-every 0` (bez podglądu), `--save-dir models/neat_run1` (żeby nie nadpisać genomu),
  `--fitness reward` (fitness = suma nagród z `CarEnv`, czyli ten sam sygnał, który optymalizuje PPO).
* PPO: `--render-every 0`, `--n-envs 8` (liczba równoległych środowisk), `--save-dir models/ppo_run1`,
  `--scenario test_track_g`. Hiperparametry: `python -m simulation.train_ppo -h`.

## Ewaluacja (te same miary dla PPO i NEAT)

```bash
python -m simulation.evaluate --algo neat --model models/best_neat_genome.pkl
python -m simulation.evaluate --algo ppo  --model models/ppo_track_02/best_model.zip

# zmienna trakcja: przyczepność wszystkich nawierzchni x1.0 / x0.5 / x0.25, kilka tras, zapis do CSV
python -m simulation.evaluate --algo ppo --model models/ppo_track_02/best_model.zip \
    --scenario track_02 test_track_g test_track_ice --mu-scale 1 0.5 0.25 \
    --episodes 5 --randomize-spawn --out results/eval.csv

# krzywe uczenia obu metod (oś X: kroki środowiska i czas treningu)
python -m simulation.plot_training --ppo models/ppo_track_02 --neat models/neat_log.csv --lap-length 401.3
```

Miary: odsetek ukończonych okrążeń, liczba okrążeń w limicie czasu, czas 1. okrążenia (start zatrzymany),
najlepszy czas okrążenia, odsetek wyjazdów poza tor, postęp wzdłuż toru, średnia prędkość, poślizg boczny, suma nagrody.

## Pomiar postępu i okrążeń

`simulation/engine/progress.py` liczy dla każdego punktu toru odległość geodezyjną (po nawierzchni, bez trawy)
od linii startu. Linia startu przechodzi przez `spawn_point` prostopadle do kierunku startowego. Na tej podstawie
`CarEnv`:

* nagradza **postęp wzdłuż toru** (`reward_mode="progress"`, domyślnie), więc jazda w kółko albo pod prąd
  nie daje nagrody. Pierwotna nagroda za drogę wzdłuż osi auta jest dostępna jako `reward_mode="distance"`,
* zwraca w `info`: `progress`, `laps`, `lap_times`, `sim_time`, `lap_length`.

Trasy i punkty startowe są zdefiniowane w `simulation/scenarios.py` (`track_02`, `test_track_g`, `test_track_ice`).

## Struktura

```
simulation/
  engine/      car_physics.py, track.py, sensors.py, progress.py
  envs/        car_env.py (Gymnasium), test_env.py
  render/      pygame_viewer.py
  scenarios.py wspólne definicje tras
  train_neat.py, train_ppo.py, evaluate.py, plot_training.py
  configs/     neat_config.txt
models/        zapisane genomy / modele
```
