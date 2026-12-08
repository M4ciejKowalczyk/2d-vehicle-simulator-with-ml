"""
Seria eksperymentów na wielu trasach (5x PPO + 5x NEAT + pełna ewaluacja + wykresy), wersja przeniesiona
z gałęzi poprawiona-fizyka (dawny run_experiments.py w katalogu głównym repozytorium).

Trening: trasy treningowe (grupa `train`) w obu kierunkach, ten sam budżet kroków środowiska dla obu metod.
Ewaluacja:
  A) wszystkie trasy zestawu (train + test, zero-shot) przy mnożnikach przyczepności --mu-scale,
  B) odporność na szum obserwacji (--obs-noise) na trasach testowych.
Trajektorie zapisywane są dla pierwszego ziarna (wejście dla simulation.plot_analysis).

Uruchomienie (z katalogu głównego repozytorium):
    python -m simulation.run_multitrack --ppo-budget 1500000 --neat-budget 10000000 --seeds 0 1 2 3 4
    python -m simulation.run_multitrack --skip-train      # tylko ponowna ewaluacja i wykresy
    python -m simulation.run_multitrack --dry-run         # podgląd poleceń

Wyniki: <out-dir>/eval_main.csv, eval_noise.csv, traj/, fig_learning_curves.png; modele w <models-dir>/.
Pełniejszy runner (równoległe zadania, logi, summary.md, regulator referencyjny): simulation.run_experiments.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys


def run_cmd(cmd: list[str], dry: bool = False) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description="Seria eksperymentów PPO vs NEAT na wielu trasach")
    p.add_argument("--ppo-budget", type=int, default=1_500_000, help="Budżet kroków środowiska dla PPO")
    p.add_argument("--neat-budget", type=int, default=10_000_000,
                   help="Budżet kroków środowiska dla NEAT (domyślnie jak w pierwotnej wersji skryptu: "
                        "większy niż PPO, bo krok NEAT jest tańszy)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--train", nargs="+", default=["train"], help="Trasy treningowe (lub grupa)")
    p.add_argument("--no-reverse", action="store_true", help="Trening tylko w kierunku domyślnym tras")
    p.add_argument("--eval", nargs="+", default=["multitrack"], help="Trasy ewaluacji głównej (lub grupa)")
    p.add_argument("--noise-eval", nargs="+", default=["test"], help="Trasy ewaluacji z szumem obserwacji")
    p.add_argument("--eval-reverse", action="store_true", help="Ewaluacja także w przeciwnym kierunku tras")
    p.add_argument("--mu-scale", nargs="+", default=["1.0", "0.5"], help="Mnożniki przyczepności w ewaluacji")
    p.add_argument("--obs-noise", nargs="*", default=["0.03", "0.06"], help="Odchylenia std szumu obserwacji")
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--n-envs", type=int, default=None, help="Środowiska równoległe PPO (domyślnie jak train_ppo)")
    p.add_argument("--workers", type=int, default=None, help="Procesy NEAT (domyślnie jak train_neat)")
    p.add_argument("--out-dir", default="results/multitrack")
    p.add_argument("--models-dir", default="models/multitrack")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Wypisz polecenia bez uruchamiania")
    args = p.parse_args()

    py = sys.executable
    dry = args.dry_run
    if not dry:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(args.models_dir, exist_ok=True)

    ppo_dirs = [os.path.join(args.models_dir, f"ppo_s{s}") for s in args.seeds]
    neat_dirs = [os.path.join(args.models_dir, f"neat_s{s}") for s in args.seeds]
    reverse = [] if args.no_reverse else ["--include-reverse"]
    eval_reverse = ["--include-reverse"] if args.eval_reverse else []

    # =========================================================================
    # 1. TRENING SEKWENCYJNY (PPO, potem NEAT) - izolacja zasobów CPU
    # =========================================================================
    if not args.skip_train:
        for s, save_dir in zip(args.seeds, ppo_dirs):
            if os.path.exists(os.path.join(save_dir, "final_model.zip")):
                print(f"[SKIP] Model PPO już istnieje: {save_dir}")
                continue
            cmd = [py, "-m", "simulation.train_ppo", "--scenario", *args.train, *reverse,
                   "--steps", str(args.ppo_budget), "--eval-every", "25000", "--render-every", "0",
                   "--seed", str(s), "--save-dir", save_dir]
            if args.n_envs:
                cmd += ["--n-envs", str(args.n_envs)]
            run_cmd(cmd, dry)

        for s, save_dir in zip(args.seeds, neat_dirs):
            if os.path.exists(os.path.join(save_dir, "run_info.json")):
                print(f"[SKIP] Genom NEAT już istnieje: {save_dir}")
                continue
            # --gens 100000: trening kończy budżet kroków, nie domyślny limit 50 generacji
            cmd = [py, "-m", "simulation.train_neat", "--scenario", *args.train, *reverse,
                   "--max-env-steps", str(args.neat_budget), "--gens", "100000", "--fitness", "reward",
                   "--randomize-spawn", "--render-every", "0", "--seed", str(s), "--save-dir", save_dir]
            if args.workers:
                cmd += ["--workers", str(args.workers)]
            run_cmd(cmd, dry)

    # =========================================================================
    # 2. EWALUACJA (zero-shot na trasach testowych, degradacja mu, szum sensoryczny)
    # =========================================================================
    eval_main_csv = os.path.join(args.out_dir, "eval_main.csv")
    eval_noise_csv = os.path.join(args.out_dir, "eval_noise.csv")
    traj_dir = os.path.join(args.out_dir, "traj")

    if not args.skip_eval:
        if not dry:
            for path in (eval_main_csv, eval_noise_csv):
                if os.path.exists(path):
                    os.remove(path)

        models_to_eval = (
            [("ppo", os.path.join(d, "best_model.zip"), s) for s, d in zip(args.seeds, ppo_dirs)]
            + [("neat", os.path.join(d, "best_neat_genome.pkl"), s) for s, d in zip(args.seeds, neat_dirs)]
        )

        for algo, model_path, seed in models_to_eval:
            if not dry and not os.path.exists(model_path):
                print(f"[WARN] Brak modelu: {model_path}")
                continue

            # A) Ewaluacja główna: wszystkie trasy (train + test) i degradacja przyczepności
            cmd_main = [py, "-m", "simulation.evaluate", "--algo", algo, "--model", model_path,
                        "--scenario", *args.eval, *eval_reverse, "--mu-scale", *args.mu_scale,
                        "--episodes", str(args.eval_episodes), "--randomize-spawn", "--seed", "100",
                        "--out", eval_main_csv]
            # Trajektorie tylko dla pierwszego ziarna (żeby nie tworzyć tysięcy plików)
            if seed == args.seeds[0]:
                cmd_main += ["--save-trajectory", traj_dir]
            run_cmd(cmd_main, dry)

            # B) Odporność na szum sensoryczny (zbiór testowy, nominalna przyczepność)
            for noise in args.obs_noise:
                run_cmd([py, "-m", "simulation.evaluate", "--algo", algo, "--model", model_path,
                         "--scenario", *args.noise_eval, *eval_reverse, "--mu-scale", "1.0",
                         "--obs-noise", noise, "--episodes", str(args.eval_episodes), "--randomize-spawn",
                         "--seed", "200", "--out", eval_noise_csv], dry)

    # =========================================================================
    # 3. KRZYWE UCZENIA (średnia ± odch. std. po ziarnach; oś kroków i oś czasu)
    # =========================================================================
    run_cmd([py, "-m", "simulation.plot_training", "--aggregate",
             "--ppo", *ppo_dirs,
             "--neat", *[os.path.join(d, "neat_log.csv") for d in neat_dirs],
             "--out", os.path.join(args.out_dir, "fig_learning_curves.png")], dry)

    print(f"\nGotowe! Wyniki w: {args.out_dir}")
    print("Wykresy degradacji, stylu jazdy i trajektorii: python -m simulation.plot_analysis ...")


if __name__ == "__main__":
    main()
