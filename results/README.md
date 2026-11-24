> **Uwaga (24.11.2026, gałąź `fizyka-pacejka`):** poniższe wyniki dotyczą poprzedniej fizyki (liniowa opona,
> μ asfaltu = 15, akcja `[gaz, skręt]`). Po wprowadzeniu modelu Pacejki, realnych μ, koła tarcia, ABS/ASR
> i akcji `[skręt, gaz, hamulec]` są nieaktualne; nowe wyniki: `python -m simulation.run_experiments`.
> Okrążenie `track_02` przy μ = 1 trwa teraz ok. 30-40 s (wcześniej ~16 s), bo pojazd musi hamować przed zakrętami.

# Wyniki wstępne (03.11.2026)

Pierwsze porównanie PPO i NEAT na obecnej fizyce (liniowa opona z obcięciem do μ·F_z, μ asfaltu = 15).
**Po wprowadzeniu modelu Pacejki i realnych μ trzeba przetrenować oba algorytmy i powtórzyć pomiary.**

Ewaluacja: `simulation/evaluate.py`, trasa `track_02` (okrążenie ≈ 401 m po linii wewnętrznej),
5 przejazdów z losowym szumem startu (±0,5 m, ±0,08 rad), limit 4000 kroków = 160 s. Surowe dane: `eval.csv`.

| agent | trening | μ ×1,0 | μ ×0,5 | μ ×0,25 | μ ×0,1 | inne trasy |
|---|---|---|---|---|---|---|
| PPO (`models/ppo_track_02`) | 1,0 mln kroków, losowy start | 100%, najl. okr. 16,37 s | 100%, 16,91 s | 100%, 18,51 s | 0% | 0% |
| NEAT, genom z repo (`models/best_neat_genome.pkl`) | stały start | 100%, 17,26 s | 100%, 17,27 s | 0% | 0% | 0% |
| NEAT, `--randomize-spawn --episodes-per-genome 3 --fitness reward` (`models/neat_track_02_robust`) | 25 generacji, 2,0 mln kroków | 100%, 16,11 s | 80%, 16,19 s | 0% | 0% | 0% |

Procent = odsetek przejazdów z co najmniej jednym ukończonym okrążeniem (w praktyce 8–9 okrążeń bez wyjazdu).

Obserwacje:

* Na trasie treningowej przy nominalnym tarciu obie metody są porównywalne (16,1–16,4 s na okrążenie).
* PPO lepiej znosi obniżenie przyczepności (kończy okrążenia przy μ ×0,25), mimo że trenowane było tylko przy μ ×1.
* Żaden agent nie radzi sobie na innych trasach (`test_track_g`, `test_track_ice`): wszystkie trenowane były na jednej trasie.
  Do badania generalizacji potrzebny jest trening na kilku trasach (albo trasach losowych).
* NEAT trenowany z jednego, stałego punktu startowego jest kruchy: świeżo wytrenowany genom (fitness `distance`)
  przy szumie startu wypadał w 80% przejazdów. Z `--randomize-spawn --episodes-per-genome 3` uczy się wolniej
  (więcej kroków na generację), ale wynik jest stabilny.
* Pierwotna nagroda / fitness za drogę wzdłuż osi auta pozwalała „jeździć w kółko”: w 1. generacji NEAT najlepszy
  osobnik miał fitness 389 przy 3,5 m rzeczywistego postępu. Stąd domyślna nagroda za postęp wzdłuż toru.
* Czasy treningu na wykresie `training_curves.png` nie są miarodajne: przebiegi częściowo szły równolegle na 2 rdzeniach.
  Do pracy trzeba powtórzyć treningi osobno i dla kilku ziaren losowych.
