# 2d-vehicle-simulator-with-ml

Autorskie środowisko 2D (dynamiczny model rowerowy z nieliniowym modelem opon Pacejki, strefy o różnej
przyczepności, mapy wysokości, percepcja przez raycasting, interfejs Gymnasium) oraz trening sterowników
neuronowych metodami **PPO** i **NEAT**.

Film z przejazdami agentów: https://youtu.be/7YHksOuSknw

## Instalacja

Wymagany Python 3.10 lub nowszy (sprawdzone na Windows 11 z Pythonem 3.10 i na Linuksie z Pythonem 3.13).
Wszystkie polecenia uruchamiamy z katalogu głównego repozytorium.

Windows (cmd):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Przy kolejnym uruchomieniu wystarczy aktywować środowisko (`.venv\Scripts\activate` lub `source .venv/bin/activate`).

## Krótki przewodnik: jak obejrzeć agentów i samemu pojeździć

**1. Jazda wytrenowanego agenta.** W `models/finalne/` są cztery modele pokazane na filmie. Okno z podglądem
zamyka się po przejechaniu dwóch okrążeń, a w konsoli pojawia się tabela z wynikiem (czas okrążenia, prędkość, poślizg).

| Model | Co pokazuje | Polecenie |
|---|---|---|
| `ppo_seriaA.zip` | PPO trenowane przy nominalnej przyczepności, trasa treningowa | `python -m simulation.evaluate --algo ppo --model models/finalne/ppo_seriaA.zip --render --episodes 1 --max-laps 2` |
| `neat_seriaA.pkl` | NEAT z tej samej serii (sieć z 3 połączeniami) | `python -m simulation.evaluate --algo neat --model models/finalne/neat_seriaA.pkl --render --episodes 1 --max-laps 2` |
| `ppo_seriaB.zip` | PPO trenowane z losową przyczepnością, trasa ze strefami mokrego asfaltu, żwiru i lodu | `python -m simulation.evaluate --algo ppo --model models/finalne/ppo_seriaB.zip --scenario track_02_zones --render --episodes 1 --max-laps 2` |
| `neat_seriaB.pkl` | NEAT trenowany z losową przyczepnością, przyczepność zmniejszona o połowę | `python -m simulation.evaluate --algo neat --model models/finalne/neat_seriaB.pkl --mu-scale 0.5 --render --episodes 1 --max-laps 2` |

**2. Co widać na ekranie.**
- Czerwony prostokąt to samochód, a linie wychodzące z niego to promienie czujników (raycasting) - na nich opiera się obserwacja agenta.
- Kolory nawierzchni: szary - asfalt (μ = 1,0), granatowoszary - mokry asfalt (0,6), beżowy - żwir (0,55), zielony - trawa (0,45), jasnoniebieski - lód (0,1).
- Panel w lewym górnym rogu: prędkość (`Speed`), prędkość wzdłużna i poprzeczna (`V_x`, `V_y`), kąt skrętu kół (`Steer`), postęp wzdłuż trasy (`Progress`), liczba okrążeń (`Laps`), kąty poślizgu opon przednich i tylnych (`Slip F`, `Slip R`), wykorzystanie przyczepności (`Grip used`, 1,0 oznacza granicę koła tarcia) oraz współczynnik tarcia pod samochodem (`Surface mu`).
- Paski na dole (`STEER`, `GAS`, `BRAKE`) to bieżąca akcja agenta.

**3. Własna jazda.** `python -m simulation.evaluate --algo human --render --episodes 1 --max-laps 2`
(na Windows także `jazda_czlowieka.bat`). Kliknij w okno z trasą, żeby przyjmowało klawisze.
Sterowanie: strzałka w górę lub W - gaz, strzałka w dół lub S - hamulec, strzałki w lewo/prawo lub A/D - skręt; działa też pad.

**4. Regulator referencyjny** (pure pursuit, zna linię środkową i mapę tarcia):
`python -m simulation.baseline_controller --scenario track_02 --render`.

**5. Inne warunki.** Każde z powyższych poleceń przyjmuje `--scenario` (np. `track_01`, `track_02_zones`,
`track_02_teren_15` - trasa z nierównościami terenu) oraz `--mu-scale` (np. `0.75` - przyczepność zmniejszona o 25%).
Pełna lista: `python -m simulation.evaluate --help`.

**6. Odtworzenie badań z rozdziału 7.** Opis w sekcji „Seria eksperymentów” poniżej; na Windows wystarczy
uruchomić `uruchom_badania.bat` (trening obu serii trwa około godziny).

## Szybki start

| Co | Polecenie |
|---|---|
| Walidacja środowiska (`check_env`) + benchmark | `python -m simulation.envs.test_env` |
| Weryfikacja modelu fizycznego (tabela + wykresy) | `python -m simulation.physics_check --plots results/physics` |
| Jazda manualna (klawiatura / kontroler) | `python -m simulation.human_player` |
| Trening PPO | `python -m simulation.train_ppo --steps 1000000` |
| Trening NEAT (równolegle) | `python -m simulation.train_neat --gens 50 --workers 8` |
| Podgląd modelu | `python -m simulation.train_ppo --play` / `python -m simulation.train_neat --play` |
| Ewaluacja (te same miary dla wszystkich) | `python -m simulation.evaluate --algo ppo --model models/ppo_track_02/best_model.zip` |
| Regulator referencyjny (pure pursuit) | `python -m simulation.baseline_controller --scenario track_02` |
| Cała seria eksperymentów PPO vs NEAT | `python -m simulation.run_experiments --out experiments/v2` |

## Model fizyczny (`simulation/engine/car_physics.py`)

* **Dynamiczny model rowerowy** (single-track): stan `v_x`, `v_y`, `yaw_rate`, pozycja i kurs.
* **Siły boczne z formuły Pacejki** (Magic Formula): `F_y = -D·sin(C·atan(Bα − E(Bα − atan Bα)))`, gdzie
  wartość szczytowa `D = μ·F_z` zależy od lokalnego tarcia i nacisku osi. Domyślnie `B_f = 10`, `B_r = 12`,
  `C = 1.9`, `E = 0.97` (tył nieco sztywniejszy → lekka podsterowność).
* **Układ kierowniczy z ograniczoną prędkością skrętu kół** (120°/s; pełny skręt w ~0.3 s) - kąt kół dąży do
  zadanego, a nie zmienia się skokowo. Rzeczywisty kąt skrętu jest częścią obserwacji.
* **Koło tarcia**: wektor sił opony (wzdłużna z napędu/hamulca + boczna z Pacejki) skalowany do `|F| ≤ μ·F_z`,
  więc przyspieszanie, hamowanie i skręcanie dzielą tę samą przyczepność.
* **Napęd na tył** z ograniczeniem siły (10 kN) i mocy (120 kW); **hamulce** z rozdziałem 65/35.
* **ABS i ASR** (domyślnie włączone, `VehicleParams.abs_enabled / tcs_enabled`): siła hamowania/napędu osi
  ograniczana do 0.95·μ·F_z, czyli brak blokady i buksowania kół (jak w typowym współczesnym aucie).
  Wyłączenie daje trudniejszy wariant do badań.
* **Transfer obciążenia** między osiami przy przyspieszaniu/hamowaniu (wysokość środka ciężkości 0.55 m).
* Opór powietrza, opór toczenia zależny od nawierzchni, składowa grawitacji na zboczach (mapa wysokości).
* Poniżej 2 m/s model kinematyczny; całkowanie półjawną metodą Eulera z **podkrokami ≤ 5 ms**
  (sztywność opon przy małej prędkości destabilizuje jawny Euler przy kroku 20 ms).
* Wszystkie parametry w `VehicleParams` (masa, moment bezwładności, rozkład osi, opony, napęd, hamulce...);
  `CarEnv(vehicle_params=...)` pozwala je zmieniać bez ruszania kodu.

Wynik `python -m simulation.physics_check` (płaska, jednorodna nawierzchnia):

| nawierzchnia | μ | 0-100 km/h | hamowanie 100→0 | teoria v²/(2μg) | maks. przysp. boczne |
|---|---|---|---|---|---|
| asfalt | 1.00 | 6.9 s | 40.2 m | 39.3 m | 0.96 g |
| mokry asfalt | 0.60 | 11.3 s | 66.0 m | 65.5 m | 0.57 g |
| żwir | 0.55 | 14.4 s | 68.6 m | 71.5 m | 0.51 g |
| trawa | 0.45 | - | 73.0 m | 87.4 m | 0.39 g |
| lód | 0.10 | - | 341 m | 393 m | 0.09 g |

(Krótsza od teorii droga na trawie i lodzie wynika z oporu toczenia i oporu powietrza.)

### Nawierzchnie (`simulation/engine/track.py`, kolory w plikach PNG tras)

| ID | nawierzchnia | μ | C_rr | kolor RGB |
|---|---|---|---|---|
| 0 | asfalt | 1.00 | 0.015 | (100, 100, 100) |
| 1 | trawa (poza torem) | 0.45 | 0.100 | (34, 139, 34) |
| 2 | lód | 0.10 | 0.010 | (200, 240, 255) |
| 3 | mokry asfalt | 0.60 | 0.015 | (70, 90, 120) |
| 4 | żwir | 0.55 | 0.040 | (170, 140, 100) |

## Środowisko (`simulation/envs/car_env.py`)

* **Obserwacja (29)**: 11 promieni raycastingu (odległość do krawędzi toru), 6 sond tarcia i 6 sond nachylenia
  przed pojazdem, `v_x`, `v_y`, prędkość obrotu, μ pod pojazdem, nachylenie wzdłużne, kąt skrętu kół. Tarcie normalizowane stałą
  `MU_NORM = 1.0` (suchy asfalt), więc przy teście `--mu-scale 0.5` agent „widzi” niższą przyczepność.
* **Akcja** (`action_mode`):
  * `separate` (domyślnie): `[skręt, gaz, hamulec]`, każda składowa w [-1, 1]; pedały = `max(0, a)`;
  * `combined`: `[skręt, a]`, gdzie `a > 0` to gaz, a `a < 0` to hamulec.
  Tryb jest zapisywany w modelu (PPO: wymiar przestrzeni akcji, NEAT: atrybut genomu), a ewaluacja dobiera go sama.
* **Nagroda**: postęp wzdłuż toru [m] − drobne kary za poślizg boczny, szarpanie kierownicą i czas;
  −100 za wyjazd poza tor (2 koła na trawie) i −100 za utknięcie (3 s poniżej 1 m/s) albo jazdę pod prąd
  (cofnięcie o 30 m względem najlepszego postępu); każde z tych zdarzeń kończy epizod. Wcześniejsze kary
  (−10 / −5) przy realnej przyczepności sprawiały, że dla PPO (γ = 0.99) wypadnięcie z toru było prawie
  bezkosztowe w porównaniu z szybką jazdą, a przy nierównych karach agent uczył się zatrzymywać przed
  zakrętami. Kary można zmienić parametrami `offtrack_penalty`, `stop_penalty` (opcjonalnie `slide_penalty`).
* **Losowy start na trasie** (`random_start=True`, domyślnie w treningu PPO i NEAT): losowy punkt linii
  środkowej, przesunięcie boczne, kurs wzdłuż toru i prędkość 0-12 m/s (30% startów z postoju - polityka
  musi umieć ruszyć z miejsca, tak jak w ewaluacji). Bez tego agenci długo utykali na pierwszym
  ciasnym zakręcie po długiej prostej (lokalne optimum „pełny gaz i wypadnięcie”). Ewaluacja zawsze startuje
  z linii startu, z miejsca.
* `info` zawiera m.in. `progress`, `laps`, `lap_times`, `sliding_frac` (udział czasu w poślizgu: któraś oś
  za szczytem charakterystyki opony albo żądana siła wzdłużna > μ·F_z) i `grip_usage_mean`.

## Trasy (`simulation/scenarios.py`)

| scenariusz | opis | okrążenie |
|---|---|---|
| `track_02` | trasa referencyjna (treningowa) | 401 m |
| `track_02_zones` | ta sama geometria + lokalne strefy: mokry asfalt i żwir w zakrętach, lód na prostej | 401 m |
| `track_01` | inna geometria, ciasne zakręty (skala 0.2 m/px) | 658 m |
| `gen_01`, `gen_02` | losowe pętle z generatora | 374 / 364 m |
| `gen_03`, `gen_04` | losowe pętle ze strefami mokrego asfaltu, żwiru i lodu | ~365 / ~344 m |
| `test_track_g` | pierścień ze wzniesieniami (mapa wysokości) | - |
| `test_track_ice` | szeroka pętla z dużymi strefami lodu | - |

Nowe trasy: `python -m simulation.track_generator random --seed 5 [--zones] --out simulation/assets/gen_05.png`
(plik `gen_*.png` z JSON-em obok rejestruje się automatycznie) albo strefy na istniejącej trasie:
`python -m simulation.track_generator zones --scenario track_02 --out simulation/assets/track_02_zones.png`.

## Trening

```bash
# PPO (Stable-Baselines3); --n-envs = liczba środowisk równoległych
python -m simulation.train_ppo --steps 2000000 --n-envs 8 --seed 0 --render-every 0
# NEAT (neat-python); populacja oceniana równolegle w --workers procesach, zatrzymanie po budżecie kroków
python -m simulation.train_neat --max-env-steps 2000000 --gens 100000 --workers 8 --seed 0 --render-every 0
# trening na kilku trasach (generalizacja)
python -m simulation.train_ppo  --scenario track_02 gen_01 gen_02 --steps 3000000
python -m simulation.train_neat --scenario track_02 gen_01 gen_02 --max-env-steps 3000000 --gens 100000
```

Przydatne opcje: `--action-mode separate|combined`, `--no-random-start`, `--mu-scale-range 0.4 1.0` (losowa
przyczepność w każdym epizodzie - trening odporności na zmienną trakcję), `--save-dir`, PPO: `--ent-coef`
(domyślnie 0.01), `--gamma` (domyślnie 0.995 - dłuższy horyzont, potrzebny do nauki hamowania przed
zakrętami), `--log-std-init` (domyślnie -1.0) i `--log-std-init-steer` (domyślnie -2.0; przy dużej prędkości
kilka stopni skrętu kół to ~1 g przyspieszenia bocznego, więc szum eksploracji na skręcie musi być mały),
`--max-time MIN` (limit czasu
uczenia zamiast liczby kroków; obie metody), NEAT: `--fitness reward|distance`
(domyślnie `reward` = ten sam sygnał co PPO), `--episodes-per-genome`, `--randomize-spawn`.

**Curriculum przyczepności** (`--mu-curriculum 2.0 --curriculum-frac 0.5`, obie metody): trening zaczyna się przy
dwukrotnie większej przyczepności i w pierwszej połowie budżetu schodzi liniowo do docelowej (1.0 albo przedział
z `--mu-scale-range`). Bez tego PPO długo utyka na pierwszym ciasnym zakręcie: wjeżdża za szybko, przednie koła
przekraczają szczyt charakterystyki opony i auto wypada z toru; przy większym μ zakręt da się pokonać szybciej,
a potem agent stopniowo uczy się wcześniej hamować. PPO ma też opcję `--use-sde` (gSDE - szum eksploracji
skorelowany w czasie).

NEAT zapisuje w katalogu wyników `neat_log.csv` (fitness, kroki, czas, postęp, **liczba neuronów ukrytych
i połączeń, liczba gatunków**) oraz `history/gen_XXX.pkl` (najlepszy genom każdej generacji).

## Ewaluacja i punkty odniesienia

```bash
# te same miary dla PPO, NEAT, człowieka i regulatora referencyjnego
python -m simulation.evaluate --algo ppo --model models/ppo_track_02/best_model.zip \
    --scenario track_02 track_02_zones track_01 gen_03 --mu-scale 1 0.75 0.5 \
    --episodes 5 --randomize-spawn --out results/eval.csv
# człowiek (human baseline): 3 okrążenia, wynik do CSV w tym samym formacie
python -m simulation.human_player --laps 3 --attempts 5 --out results/human.csv --name Maciek
# regulator pure pursuit (zna linię środkową - punkt odniesienia, nie konkurent)
python -m simulation.baseline_controller --scenario track_02 track_02_zones --mu-scale 1 0.5 --out results/baseline.csv
```

Miary: odsetek ukończonych okrążeń, liczba okrążeń, czas 1. i najlepszego okrążenia, wyjazdy, postęp, średnia
prędkość, poślizg boczny, **udział czasu w poślizgu**, **średnie wykorzystanie przyczepności**, suma nagrody.

## Seria eksperymentów (rozdział 7 pracy)

Badania z pracy to dwie serie po 5 ziaren × (PPO + NEAT), 1,5 mln kroków środowiska na przebieg:
seria A przy nominalnej przyczepności (`experiments/v2`) i seria B z przyczepnością losowaną w każdym
epizodzie z przedziału ×0,5-1,0 (`experiments/v2_mu`). Ocena: 5 tras × μ ×{1; 0,75; 0,5} × 5 przejazdów
oraz regulator referencyjny.

```bash
# obie serie naraz (na komputerze z 24 wątkami ok. 1 h); po przerwaniu wystarczy uruchomić ponownie
python -m simulation.run_all_series --seeds 0 1 2 3 4 --jobs 11

# pojedyncza seria
python -m simulation.run_experiments --out experiments/v2 --seeds 0 1 2 3 4 --baseline --resume
python -m simulation.run_experiments --out experiments/v2_mu --seeds 0 1 2 3 4 --train-mu-range 0.5 1.0 --resume
python -m simulation.run_experiments --dry-run                      # podgląd poleceń
# porównanie przy równym czasie obliczeń zamiast równej liczby kroków (wszystkie treningi naraz)
python -m simulation.run_experiments --out experiments/v2_czas --seeds 0 1 2 3 4 --max-time 25 --jobs 10 --baseline --resume

# tablice LaTeX i wykresy do rozdziału 7
python -m simulation.report --series A=experiments/v2 B=experiments/v2_mu --out results/raport_v2
```

Na Windows to samo robi `uruchom_badania.bat` (tworzy `.venv`, instaluje biblioteki, uruchamia obie serie;
stan w `STATUS_BADAN.txt`), a przejazd człowieka - `jazda_czlowieka.bat` (wynik w `experiments/czlowiek.csv`).

W katalogu serii powstają: modele, `eval.csv` (trasy × mnożniki μ × przejazdy), `training_curves.png`
(średnia ± odch. std. po ziarnach), `neat_topology_sX.png` oraz `summary.md`. `report.py` tworzy
`tab_referencyjna.tex`, `tab_trakcja.tex`, `tab_generalizacja.tex`, `tab_trening.tex`, wykresy
`trakcja.png`, `czasy_okrazen.png`, `miejsca_awarii.png` oraz `podsumowanie.json`. Porównanie jest uczciwe
względem kroków środowiska i zasobów: każdy przebieg korzysta z jednego wątku (`--workers 1`).

## Trening na wielu trasach (gałąź `multitrack-env`)

Zestaw tras do badania generalizacji: trzy treningowe i cztery testowe (niewidziane w treningu, ocena
zero-shot). Każdą można przejechać w kierunku domyślnym albo przeciwnym (wariant `<trasa>_rev`).

| grupa | trasy | okrążenie |
|---|---|---|
| `train` | `train_01_basic` (geometria jak `track_02`, plamy lodu), `train_02_mixed_grip` (żwir i lód), `train_03_hills` (wzniesienia) | 401 / 1372 / 624 m |
| `test` | `test_01_geometry` (sama geometria), `test_02_grip_traps` (pułapki żwiru i lodu), `test_03_elevations` (wzniesienia), `test_04_shortcuts` (odgałęzienia i skróty) | 1242 / 1408 / 850 / 1347 m |

Grupy (`train`, `test`, `multitrack` = obie, `all` = wszystkie trasy) można podawać w `--scenario` zamiast
nazw tras. Mapy wysokości `train_03`/`test_03` są wygładzone (16 bit), a `max_height` dobrano tak, by 95.
percentyl nachylenia na torze wynosił ok. 10%.

```bash
# trening: każde środowisko to MultiTrackEnv, który losuje trasę i kierunek przy każdym resecie
python -m simulation.train_ppo  --scenario train --include-reverse --steps 3000000 --render-every 0
python -m simulation.train_neat --scenario train --include-reverse --max-env-steps 3000000 --gens 100000 --render-every 0
# ocena: trasy testowe w obu kierunkach, szum obserwacji, zapis trajektorii
python -m simulation.evaluate --algo ppo --model models/ppo_train_rev/best_model.zip --scenario train test \
    --include-reverse --mu-scale 1 0.5 --episodes 5 --randomize-spawn --save-trajectory results/traj --out results/eval_mt.csv
python -m simulation.evaluate --algo ppo --model models/ppo_train_rev/best_model.zip --scenario test \
    --include-reverse --obs-noise 0.03 --episodes 5 --out results/eval_mt_noise.csv
# cała seria (trening + ocena + krzywe uczenia + summary.md); wyniki z szumem w osobnym eval_noise.csv
python -m simulation.run_experiments --out experiments/multitrack --seeds 0 1 2 --train train --include-reverse \
    --eval train test --eval-reverse --obs-noise 0.03 0.06 --save-trajectory --baseline --resume
# wykresy: degradacja przyczepności, styl jazdy, trajektorie z profilem prędkości
python -m simulation.plot_analysis traction --csv experiments/multitrack/eval.csv --scenario test_02_grip_traps --out results/traction.png
python -m simulation.plot_analysis behavior --csv experiments/multitrack/eval.csv --scenario test_01_geometry --out results/behavior.png
python -m simulation.plot_analysis trajectory --scenario test_01_geometry \
    --traj experiments/multitrack/traj/ppo_ppo_s0_test_01_geometry_mu1.00_ep0.csv \
           experiments/multitrack/traj/neat_neat_s0_test_01_geometry_mu1.00_ep0.csv --labels PPO NEAT --out results/traj.png
```

`--track-sampling worker` (PPO) przywraca wcześniejszy podział tras: każde środowisko równoległe ma jedną
stałą trasę. `evaluate.py` zapisuje dodatkowo miary stylu jazdy (`steer_jerk`, `slip_p95`, `brake_pct`,
`full_throttle_pct`, `lidar_min_p05_m` - margines od krawędzi, `inference_us`) oraz kolumny `reverse`, `obs_noise`
i `num_params`; nowe kolumny są na końcu, więc `report.py` czyta pliki bez zmian.

## Analiza topologii NEAT

```bash
python -m simulation.neat_topology --model models/neat_track_02/best_neat_genome.pkl \
    --log models/neat_track_02/neat_log.csv --out results/neat_topology.png
```

Rysunek sieci (wejścia podpisane, waga: kolor/grubość), lista wykorzystywanych wejść oraz wykres złożoności sieci
w kolejnych generacjach. Bez Graphviz (sam matplotlib).

## Pomiar postępu i okrążeń

`simulation/engine/progress.py` liczy dla każdego punktu toru odległość geodezyjną (po nawierzchni, bez trawy)
od linii startu. Linia startu przechodzi przez `spawn_point` prostopadle do kierunku startowego. Na tej podstawie
`CarEnv` nagradza postęp wzdłuż toru (`reward_mode="progress"`; jazda w kółko albo pod prąd nie daje nagrody)
i mierzy okrążenia. `TrackProgress.centerline()` daje przybliżoną linię środkową (losowy start, regulator
referencyjny, generator stref).

## Wyniki (seria z 30.11.2026)

Trasa treningowa przy nominalnej przyczepności: PPO ukończyło 92% przejazdów (najlepsze okrążenie średnio
30,4 s), NEAT 84% (40,6 s), regulator referencyjny 100% (39,0 s). NEAT trenuje się ok. 2,4× krócej
(7,5 vs 18,3 min na 1,5 mln kroków) i daje sieci o kilkunastu parametrach (PPO: 6275). Modele trenowane przy
jednej przyczepności zawodzą przy μ ×0,75; losowanie przyczepności w treningu (seria B) poprawia odporność.
Szczegóły i testy statystyczne: rozdział 7 pracy, tablice w `results/raport_v2`.

## Modele z poprzedniej wersji fizyki

`models/best_neat_genome.pkl`, `models/neat_track_02_robust/` i `models/ppo_track_02/` oraz wyniki
w `results/` z 03.11.2026 pochodzą z poprzedniego modelu (liniowa opona, μ asfaltu = 15, akcja `[gaz, skręt]`).
Nie działają z obecnym `CarEnv` (inna przestrzeń akcji) - zostały dla historii. Do pracy trzeba wytrenować
modele od nowa (np. `run_experiments`). Modele zgodne z obecną fizyką, pokazane na filmie, są w `models/finalne/`.

## Struktura

```
simulation/
  engine/      car_physics.py (model pojazdu), track.py (nawierzchnie), sensors.py, progress.py
  envs/        car_env.py (Gymnasium), multi_track_env.py (losowanie trasy w epizodzie), test_env.py
  render/      pygame_viewer.py
  inputs/      human_inputs.py
  scenarios.py           wspólne definicje tras
  train_ppo.py, train_neat.py, evaluate.py
  run_experiments.py     seria eksperymentów + tabela zbiorcza
  plot_training.py, neat_topology.py, record_video.py
  plot_analysis.py       wykresy trakcji, stylu jazdy i trajektorii
  physics_check.py       weryfikacja modelu fizycznego
  baseline_controller.py regulator referencyjny (pure pursuit)
  human_player.py        jazda manualna / human baseline
  track_generator.py     generator tras i stref nawierzchni
  configs/     neat_config.txt
  assets/      trasy (PNG) i mapy wysokości
models/        zapisane genomy / modele
results/       wyniki ewaluacji i wykresy
```

## Podziękowania

Projekt powstał w ramach pracy inżynierskiej na Wydziale Elektroniki, Telekomunikacji i Informatyki
Politechniki Gdańskiej (autorzy: Jakub Marczak, Maciej Kowalczyk). Dziękujemy promotorowi,
dr. hab. inż. Piotrowi Mironowiczowi, za opiekę nad pracą.
