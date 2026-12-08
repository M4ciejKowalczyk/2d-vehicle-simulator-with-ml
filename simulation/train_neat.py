"""
Trening i odtwarzanie agenta NEAT (neat-python) w środowisku CarEnv.

Przykłady (z katalogu głównego repozytorium):
    python -m simulation.train_neat --gens 50                               # trening na track_02
    python -m simulation.train_neat --gens 50 --render-every 0 --workers 8  # bez podglądu, 8 procesów
    python -m simulation.train_neat --max-env-steps 2000000 --seed 1        # budżet kroków jak w PPO
    python -m simulation.train_neat --scenario track_02 gen_01 gen_02       # trening na kilku trasach
    python -m simulation.train_neat --scenario train --include-reverse      # trasy treningowe w obu kierunkach
    python -m simulation.train_neat --max-time 18 --gens 100000            # limit czasu treningu: 18 min
    python -m simulation.train_neat --play --model models/neat_track_02/best_neat_genome.pkl

Wynik treningu (katalog --save-dir, domyślnie models/neat_<scenariusze>):
    best_neat_genome.pkl  - najlepszy genom w całym treningu
    history/gen_XXX.pkl   - najlepszy genom każdej generacji (analiza ewolucji topologii)
    neat_log.csv          - statystyki generacji: fitness, kroki środowiska, czas, postęp,
                            złożoność sieci (neurony ukryte, połączenia), liczba gatunków
    run_info.json         - parametry uruchomienia i czas treningu

Fitness:
    reward   (domyślnie) - suma nagród z CarEnv, czyli ten sam sygnał, który optymalizuje PPO,
    distance (pierwotny) - droga wzdłuż osi auta + premia za prędkość - kara za szarpanie kierownicą
                           (podatny na "jazdę w kółko", zostawiony do porównań).
Limit czasu (--max-time, minuty) liczony jest od początku ewolucji (bez uruchamiania procesów roboczych).
Sprawdzany jest przed każdą generacją: nowa generacja nie startuje, jeśli przy czasie poprzedniej
przekroczyłaby limit o więcej niż połowę tego czasu (koniec możliwie blisko limitu, a nie zawsze przed nim).

Przy kilku trasach (wariantach trasa/kierunek) i/lub kilku przejazdach na genom fitness jest średnią;
każdy genom jest oceniany na wszystkich wariantach.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import random
import time

import neat
import numpy as np

from simulation.scenarios import (SCENARIO_CHOICES, curriculum_mu_range, expand_variants, make_env, make_track,
                                  variant_label)

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "neat_config.txt")
STEER = 0  # indeks skrętu w akcji (w obu trybach pierwsza składowa)
DEFAULT_ACTION_MODE = "separate"


class _StdOutReporter(neat.StdOutReporter):
    """Jak StdOutReporter, ale bez komunikatu o progu fitness (trening ma stały budżet generacji/kroków)."""

    def found_solution(self, config, generation, best):
        pass


ACTION_DIMS = {"separate": 3, "combined": 2}


def load_config(path: str, action_mode: str | None = None) -> neat.Config:
    """Wczytuje konfigurację; action_mode nadpisuje liczbę wyjść sieci (3 = separate, 2 = combined)."""
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, path)
    if action_mode is not None:
        n_out = ACTION_DIMS[action_mode]
        config.genome_config.num_outputs = n_out
        config.genome_config.output_keys = list(range(n_out))
    return config


def genome_action_mode(genome, default: str = "separate") -> str:
    """Tryb akcji zapisany w genomie podczas treningu (atrybut action_mode)."""
    return getattr(genome, "action_mode", default)


# ---------------------------------------------------------------------------
# Ewaluacja genomu (w procesie głównym albo w procesach roboczych)
# ---------------------------------------------------------------------------
_WORKER = {}


def _init_worker(config_path, variants, max_steps, randomize_spawn, fitness_mode, episodes_per_genome,
                 action_mode="separate", random_start=False, mu_scale_range=None):
    """:param variants: lista wariantów [(trasa, reverse)]; oba kierunki trasy współdzielą obiekt Track."""
    _WORKER["config"] = load_config(config_path, action_mode)
    tracks = {}
    _WORKER["envs"] = []
    for sc, rev in variants:
        if sc not in tracks:
            tracks[sc] = make_track(sc)
        _WORKER["envs"].append(make_env(sc, track=tracks[sc], reverse=rev, max_episode_steps=max_steps,
                                        randomize_spawn=randomize_spawn, action_mode=action_mode,
                                        random_start=random_start, mu_scale_range=mu_scale_range))
    _WORKER["fitness_mode"] = fitness_mode
    _WORKER["episodes"] = episodes_per_genome


def run_genome_episode(net, env, seed=None, fitness_mode="reward"):
    """Jeden przejazd sieci; zwraca (fitness, info z ostatniego kroku)."""
    obs, info = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    total_steer_jerk = 0.0
    prev_steer = 0.0
    while not done:
        action = np.array(net.activate(obs), dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        total_steer_jerk += abs(float(action[STEER]) - prev_steer)
        prev_steer = float(action[STEER])

    if fitness_mode == "reward":
        # Bez obcinania do zera: przy dużej karze za wyjazd wiele słabych sieci miałoby fitness 0
        # i selekcja nie odróżniałaby ich od siebie (neat-python obsługuje ujemny fitness)
        return float(total_reward), info

    # Pierwotna funkcja fitness (droga wzdłuż osi auta)
    distance = info["distance"]
    steps = max(1, info["steps"])
    if distance < 2.0:
        return 0.0, info
    avg_speed_bonus = (distance / (steps * env.dt * env.frame_skip)) * 0.5
    smoothness_penalty = (total_steer_jerk / steps) * 2.0
    return max(0.0, float(distance + avg_speed_bonus - smoothness_penalty)), info


def _eval_genome_task(task):
    """Ocena jednego genomu na wszystkich trasach treningowych (funkcja dla puli procesów)."""
    genome_id, genome, generation, mu_range = task
    if mu_range is not None:
        for env in _WORKER["envs"]:
            env.set_mu_scale_range(mu_range)
    net = neat.nn.FeedForwardNetwork.create(genome, _WORKER["config"])
    fits, progress, lap_frac, laps, steps = [], [], [], [], 0
    for si, env in enumerate(_WORKER["envs"]):
        for k in range(_WORKER["episodes"]):
            # Te same ziarna dla całej generacji -> genomy oceniane w identycznych warunkach
            seed = generation * 1000 + si * 100 + k
            f, info = run_genome_episode(net, env, seed=seed, fitness_mode=_WORKER["fitness_mode"])
            fits.append(f)
            progress.append(info["progress"])
            lap_frac.append(info["progress"] / info["lap_length"])
            laps.append(info["laps"])
            steps += info["steps"]
    return genome_id, float(np.mean(fits)), {
        "progress": float(np.mean(progress)),
        "lap_frac": float(np.mean(lap_frac)),
        "laps": int(min(laps)),
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Trener
# ---------------------------------------------------------------------------
class NeatTrainer:
    LOG_FIELDS = ["generation", "best_fitness", "mean_fitness", "env_steps", "cum_env_steps",
                  "gen_time_s", "cum_time_s", "best_progress_m", "best_laps", "best_lap_frac",
                  "best_hidden", "best_conns", "mean_hidden", "mean_conns", "n_species"]

    def __init__(self, config_path, scenarios, max_steps=1500, render_every_n_gen=5, save_dir="./models",
                 fitness_mode="reward", episodes_per_genome=1, randomize_spawn=False, workers=1,
                 save_history=True, action_mode="separate", random_start=False, mu_scale_range=None,
                 mu_curriculum=None, curriculum_frac=0.5, budget_steps=None, max_generations=None,
                 budget_time_s=None):
        self.config_path = config_path
        self.action_mode = action_mode
        self.config = load_config(config_path, action_mode)
        # Lista wariantów [(trasa, reverse)]; same nazwy tras oznaczają jazdę w kierunku domyślnym
        self.scenarios = [v if isinstance(v, tuple) else (v, False) for v in scenarios]
        self.max_steps = max_steps
        self.render_every_n_gen = render_every_n_gen
        self.save_dir = save_dir
        self.save_history = save_history
        self.population = None  # ustawiane po utworzeniu populacji (liczba gatunków w logu)
        os.makedirs(self.save_dir, exist_ok=True)
        if save_history:
            os.makedirs(os.path.join(self.save_dir, "history"), exist_ok=True)

        self.log_path = os.path.join(self.save_dir, "neat_log.csv")
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(self.LOG_FIELDS)

        init_args = (config_path, self.scenarios, max_steps, randomize_spawn, fitness_mode, episodes_per_genome,
                     action_mode, random_start, mu_scale_range)
        self.workers = max(1, int(workers))
        if self.workers > 1:
            # "spawn" działa tak samo na Windows i Linux
            self.pool = mp.get_context("spawn").Pool(self.workers, initializer=_init_worker, initargs=init_args)
        else:
            self.pool = None
            _init_worker(*init_args)

        self.mu_scale_range = mu_scale_range
        self.mu_curriculum = mu_curriculum
        self.curriculum_frac = curriculum_frac
        self.budget_steps = budget_steps
        self.budget_time_s = budget_time_s
        self.last_gen_time = 0.0
        self.max_generations = max_generations
        self.render_env = None
        self.generation = 0
        self.cum_env_steps = 0
        self.all_time_best_fitness = -float("inf")
        self.train_start_time = time.perf_counter()

    def eval_genomes(self, genomes, config):
        self.generation += 1
        gen_start = time.perf_counter()
        mu_range = None
        if self.mu_curriculum is not None:
            # postęp treningu: czas / limit czasu, kroki / budżet albo generacje / limit generacji
            if self.budget_time_s:
                progress = (time.perf_counter() - self.train_start_time) / self.budget_time_s
            elif self.budget_steps:
                progress = self.cum_env_steps / self.budget_steps
            else:
                progress = (self.generation - 1) / max(1, self.max_generations or 1)
            final = tuple(self.mu_scale_range) if self.mu_scale_range else (1.0, 1.0)
            mu_range = curriculum_mu_range(progress, self.mu_curriculum, final, self.curriculum_frac)
            print(f"  [curriculum] mnożnik mu w generacji {self.generation}: {mu_range[0]:.2f}-{mu_range[1]:.2f}")
        tasks = [(gid, g, self.generation, mu_range) for gid, g in genomes]
        if self.pool is not None:
            results = self.pool.map(_eval_genome_task, tasks, chunksize=max(1, len(tasks) // (4 * self.workers)))
        else:
            results = [_eval_genome_task(t) for t in tasks]

        by_id = dict(genomes)
        gen_steps = 0
        best_id, best_fit, best_info = None, -float("inf"), {}
        for gid, fit, info in results:
            by_id[gid].fitness = fit
            gen_steps += info["steps"]
            if fit > best_fit:
                best_id, best_fit, best_info = gid, fit, info
        self.cum_env_steps += gen_steps
        best_genome = by_id[best_id]
        best_genome.action_mode = self.action_mode  # zapisywane w pickle -> ewaluacja dobierze tryb akcji

        n_out = config.genome_config.num_outputs
        sizes = [g.size() for g in by_id.values()]  # (liczba neuronów bez wejść, aktywne połączenia)
        best_nodes, best_conns = best_genome.size()
        n_species = len(self.population.species.species) if self.population is not None else 0
        fits = [g.fitness for g in by_id.values()]

        with open(self.log_path, "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow([
                self.generation, f"{best_fit:.3f}", f"{np.mean(fits):.3f}", gen_steps, self.cum_env_steps,
                f"{time.perf_counter() - gen_start:.2f}", f"{time.perf_counter() - self.train_start_time:.2f}",
                f"{best_info['progress']:.1f}", best_info["laps"], f"{best_info['lap_frac']:.4f}",
                best_nodes - n_out, best_conns,
                f"{np.mean([s[0] for s in sizes]) - n_out:.2f}", f"{np.mean([s[1] for s in sizes]):.2f}",
                n_species,
            ])

        if self.save_history:
            with open(os.path.join(self.save_dir, "history", f"gen_{self.generation:03d}.pkl"), "wb") as f:
                pickle.dump(best_genome, f)

        if best_fit > self.all_time_best_fitness:
            self.all_time_best_fitness = best_fit
            best_path = os.path.join(self.save_dir, "best_neat_genome.pkl")
            with open(best_path, "wb") as f:
                pickle.dump(best_genome, f)
            print(f"  --> [NOWY REKORD] fitness {best_fit:.2f} | postęp {best_info['progress']:.1f} m | "
                  f"neurony ukryte {best_nodes - n_out}, połączenia {best_conns} -> {best_path}")

        if self.render_every_n_gen > 0 and self.generation % self.render_every_n_gen == 0:
            print(f"  --> [PODGLĄD] Generacja {self.generation} | Najlepszy fitness: {best_fit:.2f}")
            self.showcase_genome(best_genome, config)

    def showcase_genome(self, genome, config):
        if self.render_env is None:
            self.render_env = make_env(self.scenarios[0][0], reverse=self.scenarios[0][1], max_episode_steps=self.max_steps, render_mode="human",
                                       action_mode=self.action_mode)
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        run_genome_episode(net, self.render_env)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        for env in _WORKER.get("envs", []):
            env.close()
        if self.render_env is not None:
            self.render_env.close()


def run_training(args) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    variants = expand_variants(args.scenario, include_reverse=args.include_reverse)
    save_dir = args.save_dir or os.path.join("models", "neat_" + run_tag(args))
    trainer = NeatTrainer(
        config_path=args.config,
        scenarios=variants,
        max_steps=args.max_steps,
        render_every_n_gen=args.render_every,
        save_dir=save_dir,
        fitness_mode=args.fitness,
        episodes_per_genome=args.episodes_per_genome,
        randomize_spawn=args.randomize_spawn,
        workers=args.workers,
        save_history=not args.no_history,
        action_mode=args.action_mode,
        random_start=not args.no_random_start,
        mu_scale_range=tuple(args.mu_scale_range) if args.mu_scale_range else None,
        mu_curriculum=args.mu_curriculum,
        curriculum_frac=args.curriculum_frac,
        budget_steps=args.max_env_steps,
        max_generations=args.gens,
        budget_time_s=60.0 * args.max_time if args.max_time else None,
    )
    population = neat.Population(trainer.config, seed=args.seed)
    trainer.population = population
    population.add_reporter(_StdOutReporter(True))
    population.add_reporter(neat.StatisticsReporter())

    print(f"Trening NEAT | warianty ({len(variants)}): {', '.join(variant_label(*v) for v in variants)} | akcja: {args.action_mode} | "
          f"populacja: {trainer.config.pop_size} | "
          f"procesy: {trainer.workers} | generacje: {args.gens}"
          + (f" | budżet kroków: {args.max_env_steps:,d}" if args.max_env_steps else "")
          + (f" | limit czasu: {args.max_time} min" if args.max_time else ""))
    start = time.perf_counter()
    trainer.train_start_time = start  # czas w neat_log.csv i curriculum liczone od początku ewolucji
    try:
        # Generacja po generacji, żeby można było zatrzymać trening po wyczerpaniu budżetu kroków lub czasu
        for _ in range(args.gens):
            if args.max_env_steps and trainer.cum_env_steps >= args.max_env_steps:
                break
            if args.max_time:
                elapsed = time.perf_counter() - start
                if elapsed + 0.5 * trainer.last_gen_time >= 60.0 * args.max_time:
                    print(f"[LIMIT CZASU] {args.max_time} min - koniec treningu po {trainer.generation} generacjach")
                    break
            gen_t0 = time.perf_counter()
            population.run(trainer.eval_genomes, 1)
            trainer.last_gen_time = time.perf_counter() - gen_t0
    except KeyboardInterrupt:
        print("\nPrzerwano trening (Ctrl+C).")
    finally:
        elapsed = time.perf_counter() - start
        trainer.close()
        info = {k: v for k, v in vars(args).items()}
        info["variants"] = [variant_label(*v) for v in variants]
        info.update(save_dir=save_dir, train_time_s=round(elapsed, 1), generations_done=trainer.generation,
                    env_steps_done=trainer.cum_env_steps, best_fitness=trainer.all_time_best_fitness)
        with open(os.path.join(save_dir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(f"\nTrening zakończony: {trainer.generation} generacji, {trainer.cum_env_steps:,d} kroków, "
              f"{elapsed / 60:.1f} min. Najlepszy fitness: {trainer.all_time_best_fitness:.2f}. Wyniki w {save_dir}")


def replay_best(args) -> None:
    model = args.model or os.path.join("models", "neat_" + run_tag(args), "best_neat_genome.pkl")
    with open(model, "rb") as f:
        genome = pickle.load(f)
    mode = genome_action_mode(genome)
    config = load_config(args.config, mode)
    sc = expand_variants(args.scenario)[0][0]
    env = make_env(sc, reverse=args.reverse, max_episode_steps=2500, render_mode="human", action_mode=mode)
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    print(f"Odtwarzanie genomu z {model} (Fitness: {getattr(genome, 'fitness', 'N/A')})...")
    try:
        while True:
            _, info = run_genome_episode(net, env)
            print(f"Koniec przejazdu -> Postęp: {info['progress']:.1f} m | Okrążenia: {info['laps']} | "
                  f"Czasy okrążeń: {[round(t, 2) for t in info['lap_times']]} | "
                  f"W poślizgu: {100 * info['sliding_frac']:.0f}% czasu | Kroki: {info['steps']}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def run_tag(args) -> str:
    """Nazwa katalogu wyników z listy tras (np. 'track_02', 'train_rev')."""
    return "+".join(args.scenario) + ("_rev" if args.include_reverse else "")


def parse_args():
    p = argparse.ArgumentParser(description="Trening i odtwarzanie NEAT w symulatorze 2D")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="Ścieżka do neat_config.txt")
    p.add_argument("--scenario", nargs="+", default=["track_02"], choices=SCENARIO_CHOICES,
                   help="Trasa (lub kilka tras) treningowych; grupy: train, test, multitrack, all")
    p.add_argument("--include-reverse", action="store_true",
                   help="Trenuj także w przeciwnym kierunku każdej trasy")
    p.add_argument("--gens", type=int, default=50, help="Maksymalna liczba generacji")
    p.add_argument("--max-env-steps", type=int, default=None,
                   help="Zatrzymaj trening po tylu krokach środowiska (porównanie z PPO przy równym budżecie)")
    p.add_argument("--max-time", type=float, default=None, metavar="MIN",
                   help="Limit czasu ewolucji w minutach (porównanie metod przy równym czasie obliczeń)")
    p.add_argument("--max-steps", type=int, default=1500, help="Limit kroków epizodu (jak w PPO)")
    p.add_argument("--action-mode", default=DEFAULT_ACTION_MODE, choices=["separate", "combined"],
                   help="separate = [skręt, gaz, hamulec] (3 wyjścia), combined = [skręt, gaz/hamulec] (2 wyjścia)")
    p.add_argument("--render-every", type=int, default=5, help="Co ile generacji podgląd lidera (0 = wyłącz)")
    p.add_argument("--fitness", default="reward", choices=["reward", "distance"],
                   help="reward = suma nagród CarEnv (jak PPO), distance = pierwotna funkcja fitness")
    p.add_argument("--episodes-per-genome", type=int, default=1, help="Przejazdy na genom na każdej trasie")
    p.add_argument("--randomize-spawn", action="store_true", help="Losowy szum pozycji startowej (jak w PPO)")
    p.add_argument("--no-random-start", action="store_true",
                   help="Start zawsze z linii startu (domyślnie trening startuje w losowym miejscu trasy, jak w PPO)")
    p.add_argument("--mu-scale-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                   help="Losowy mnożnik przyczepności w każdym epizodzie treningowym, np. 0.4 1.0")
    p.add_argument("--mu-curriculum", type=float, default=None, metavar="START",
                   help="Curriculum: start przy mnożniku mu = START, liniowo do docelowego w części budżetu")
    p.add_argument("--curriculum-frac", type=float, default=0.5, help="Ułamek budżetu (kroków) na curriculum")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Liczba procesów oceniających populację równolegle (1 = bez równoległości)")
    p.add_argument("--seed", type=int, default=0, help="Ziarno losowe (populacja początkowa i mutacje)")
    p.add_argument("--save-dir", default=None, help="Katalog wyników (domyślnie models/neat_<trasy>)")
    p.add_argument("--no-history", action="store_true", help="Nie zapisuj najlepszego genomu każdej generacji")
    p.add_argument("--play", action="store_true", help="Odtwórz zapisany genom zamiast trenować")
    p.add_argument("--model", default=None, help="Ścieżka do genomu .pkl (dla --play)")
    p.add_argument("--reverse", action="store_true", help="Odtwarzaj w przeciwnym kierunku trasy (--play)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.play:
        replay_best(args)
    else:
        run_training(args)
