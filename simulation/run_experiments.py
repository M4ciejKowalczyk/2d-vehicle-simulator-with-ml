"""
Pełna seria eksperymentów porównawczych PPO vs NEAT (rozdział z badaniami) jednym poleceniem.

    # podgląd poleceń bez uruchamiania
    python -m simulation.run_experiments --dry-run
    # domyślnie: 3 ziarna, 2 mln kroków na przebieg, trening na track_02, ewaluacja na trasach testowych
    python -m simulation.run_experiments --out experiments/v2
    # wznowienie po przerwaniu (gotowe treningi są pomijane), tylko ponowna ewaluacja i podsumowanie
    python -m simulation.run_experiments --out experiments/v2 --resume
    python -m simulation.run_experiments --out experiments/v2 --summarize-only

Dla każdego ziarna:
  1. trening PPO   (train_ppo,  --steps kroków środowiska, --workers środowisk równoległych),
  2. trening NEAT  (train_neat, ten sam budżet kroków środowiska, --workers procesów),
Potem:
  3. ewaluacja wszystkich modeli (evaluate) na trasach --eval i mnożnikach przyczepności --mu-scale,
     z losowym szumem startu, --episodes przejazdów na kombinację -> <out>/eval.csv,
  4. krzywe uczenia (średnia ± odch. std. po ziarnach) -> <out>/training_curves.png,
  5. topologie najlepszych sieci NEAT -> <out>/neat_topology_sX.png,
  6. tabela zbiorcza (średnia ± odch. std. między ziarnami) -> <out>/summary.md.

Trening na wielu trasach (gałąź multitrack-env), np. trasy treningowe w obu kierunkach i ocena zero-shot
na trasach testowych, z dodatkową oceną odporności na szum obserwacji i zapisem trajektorii:
    python -m simulation.run_experiments --out experiments/multitrack --train train --include-reverse \\
        --eval train test --eval-reverse --obs-noise 0.03 0.06 --save-trajectory
Wyniki z szumem trafiają do osobnego <out>/eval_noise.csv (eval.csv i summary.md pozostają bez szumu),
trajektorie (pierwsze ziarno) do <out>/traj/ - wejście dla simulation.plot_analysis.

Jeśli w <out> jest plik human.csv (z simulation.human_player --out <out>/human.csv), trafia do tabeli.

Porównanie przy równym czasie obliczeń (zamiast równej liczby kroków): --max-time MIN daje obu metodom ten sam
limit czasu uczenia (bez limitu kroków). Wszystkie treningi powinny wtedy działać jednocześnie (--jobs co najmniej
liczba treningów, --workers 1), żeby każdy miał to samo obciążenie procesora, np.:
    python -m simulation.run_experiments --out experiments/v2_czas --seeds 0 1 2 3 4 --max-time 18 --jobs 10 --baseline

Porównanie jest uczciwe względem liczby kroków środowiska. Czas treningu jest porównywalny tylko wtedy,
gdy obie metody dostają tyle samo rdzeni (--workers) i nic innego nie obciąża komputera.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEFAULT_EVAL = ["track_02", "track_02_zones", "track_01", "gen_03", "gen_04"]


def run(cmd, dry):
    print("\n$ " + " ".join(cmd), flush=True)
    if dry:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"   ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


def run_many(jobs, n_parallel, dry, log_dir):
    """
    Uruchamia listę zadań [(nazwa, polecenie)] po n_parallel naraz; wyjście każdego zadania trafia do
    osobnego pliku logu (żeby komunikaty równoległych treningów się nie mieszały).
    """
    if not jobs:
        return
    os.makedirs(log_dir, exist_ok=True)
    for name, cmd in jobs:
        print(f"\n[{name}] $ " + " ".join(cmd), flush=True)
    if dry:
        return

    def _one(job):
        name, cmd = job
        t0 = time.perf_counter()
        with open(os.path.join(log_dir, name + ".log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[{name}] zakończone (kod {rc}) w {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        return name, rc

    with ThreadPoolExecutor(max_workers=max(1, n_parallel)) as ex:
        results = list(ex.map(_one, jobs))
    failed = [n for n, rc in results if rc != 0]
    if failed:
        raise RuntimeError(f"Zadania zakończone błędem: {failed} (logi w {log_dir})")


def mu_args(args):
    out = ["--mu-scale-range", *[str(v) for v in args.train_mu_range]] if args.train_mu_range else []
    if args.mu_curriculum is not None:
        out += ["--mu-curriculum", str(args.mu_curriculum), "--curriculum-frac", str(args.curriculum_frac)]
    return out


def budget_args(args, steps_flag):
    """Budżet treningu: limit czasu (--max-time, bez limitu kroków) albo liczba kroków środowiska."""
    if args.max_time:
        return ["--max-time", str(args.max_time)]
    return [steps_flag, str(args.steps)]


def reverse_args(args):
    return ["--include-reverse"] if args.include_reverse else []


def train_all(args, py):
    jobs = []
    for seed in args.seeds:
        if "ppo" in args.algos:
            d = os.path.join(args.out, "models", f"ppo_s{seed}")
            if args.resume and os.path.exists(os.path.join(d, "final_model.zip")):
                print(f"[pomijam] {d} - trening zakończony")
            else:
                jobs.append((f"train_ppo_s{seed}", [
                    py, "-m", "simulation.train_ppo", *budget_args(args, "--steps"), "--seed", str(seed),
                    "--n-envs", str(args.workers), "--render-every", "0", "--save-dir", d,
                    "--action-mode", args.action_mode, "--ent-coef", str(args.ppo_ent_coef),
                    "--scenario", *args.train] + reverse_args(args) + mu_args(args)))
        if "neat" in args.algos:
            d = os.path.join(args.out, "models", f"neat_s{seed}")
            if args.resume and os.path.exists(os.path.join(d, "run_info.json")):
                print(f"[pomijam] {d} - trening zakończony")
            else:
                jobs.append((f"train_neat_s{seed}", [
                    py, "-m", "simulation.train_neat", "--gens", "100000", *budget_args(args, "--max-env-steps"),
                    "--seed", str(seed), "--workers", str(args.workers), "--render-every", "0",
                    "--randomize-spawn", "--episodes-per-genome", str(args.neat_episodes),
                    "--save-dir", d, "--action-mode", args.action_mode, "--scenario", *args.train]
                    + reverse_args(args) + mu_args(args)))
    # najdłuższe (PPO) najpierw - lepsze wypełnienie równoległych slotów
    jobs.sort(key=lambda j: 0 if "ppo" in j[0] else 1)
    run_many(jobs, args.jobs, args.dry_run, os.path.join(args.out, "logs"))


def model_paths(args):
    out = []
    for seed in args.seeds:
        if "ppo" in args.algos:
            out.append(("ppo", seed, os.path.join(args.out, "models", f"ppo_s{seed}", "best_model.zip")))
        if "neat" in args.algos:
            out.append(("neat", seed, os.path.join(args.out, "models", f"neat_s{seed}", "best_neat_genome.pkl")))
    return out


def evaluate_all(args, py):
    eval_csv = os.path.join(args.out, "eval.csv")
    parts_dir = os.path.join(args.out, "eval_parts")
    jobs, parts, noise_parts = [], [], []
    for algo, seed, path in model_paths(args):
        if not args.dry_run and not os.path.exists(path):
            print(f"[brak modelu] {path} - pomijam")
            continue
        part = os.path.join(parts_dir, f"{algo}_s{seed}.csv")
        parts.append(part)
        if (args.resume and not args.dry_run and os.path.exists(part)
                and os.path.getmtime(part) > os.path.getmtime(path)):
            print(f"[pomijam] {part} - ewaluacja aktualna")
            continue
        if not args.dry_run and os.path.exists(part):
            os.remove(part)
        cmd = [py, "-m", "simulation.evaluate", "--algo", algo, "--model", path, "--scenario", *args.eval,
               "--mu-scale", *[str(m) for m in args.mu_scale], "--episodes", str(args.episodes),
               "--randomize-spawn", "--max-steps", str(args.eval_max_steps), "--out", part]
        if args.eval_reverse:
            cmd.append("--include-reverse")
        if args.save_trajectory and seed == args.seeds[0]:
            cmd += ["--save-trajectory", os.path.join(args.out, "traj")]
        jobs.append((f"eval_{algo}_s{seed}", cmd))
        # Odporność na szum obserwacji: przy mu = 1.0, osobny plik (nie miesza się z eval.csv i summary.md)
        for noise in args.obs_noise:
            npart = os.path.join(parts_dir, f"noise_{algo}_s{seed}_{noise:g}.csv")
            noise_parts.append(npart)
            if not args.dry_run and os.path.exists(npart):
                os.remove(npart)
            ncmd = [py, "-m", "simulation.evaluate", "--algo", algo, "--model", path,
                    "--scenario", *(args.noise_eval or args.eval), "--mu-scale", "1.0",
                    "--obs-noise", str(noise), "--episodes", str(args.episodes), "--randomize-spawn",
                    "--max-steps", str(args.eval_max_steps), "--out", npart]
            if args.eval_reverse:
                ncmd.append("--include-reverse")
            jobs.append((f"eval_{algo}_s{seed}_noise{noise:g}", ncmd))
    if args.baseline:
        # regulator referencyjny jeździ tylko w kierunku domyślnym tras
        part = os.path.join(parts_dir, "baseline.csv")
        if not args.dry_run and os.path.exists(part):
            os.remove(part)
        jobs.append(("eval_baseline", [py, "-m", "simulation.baseline_controller", "--scenario", *args.eval,
                                       "--mu-scale", *[str(m) for m in args.mu_scale], "--max-laps", "100",
                                       "--max-steps", str(args.eval_max_steps), "--out", part]))
        parts.append(part)
    run_many(jobs, args.jobs, args.dry_run, os.path.join(args.out, "logs"))
    if args.dry_run:
        return
    merge_csv(parts, eval_csv)
    print(f"Wyniki ewaluacji: {eval_csv}")
    if noise_parts:
        noise_csv = os.path.join(args.out, "eval_noise.csv")
        merge_csv(noise_parts, noise_csv)
        print(f"Wyniki ewaluacji z szumem obserwacji: {noise_csv}")


def merge_csv(parts, out_path):
    """Scala pliki CSV o tym samym nagłówku w jeden."""
    header_done = False
    with open(out_path, "w", newline="") as out:
        for part in parts:
            if not os.path.exists(part):
                continue
            with open(part, newline="") as f:
                lines = f.read().splitlines()
            if not lines:
                continue
            if not header_done:
                out.write(lines[0] + "\n")
                header_done = True
            for line in lines[1:]:
                out.write(line + "\n")


def plots_all(args, py):
    ppo_dirs = [os.path.join(args.out, "models", f"ppo_s{s}") for s in args.seeds if "ppo" in args.algos]
    neat_logs = [os.path.join(args.out, "models", f"neat_s{s}", "neat_log.csv") for s in args.seeds
                 if "neat" in args.algos]
    if not args.dry_run:
        ppo_dirs = [d for d in ppo_dirs if os.path.exists(os.path.join(d, "eval_log.csv"))]
        neat_logs = [f for f in neat_logs if os.path.exists(f)]
    metric = "lap_frac" if len(args.train) > 1 else "progress"
    cmd = [py, "-m", "simulation.plot_training", "--metric", metric, "--aggregate",
           "--out", os.path.join(args.out, "training_curves.png")]
    if ppo_dirs:
        cmd += ["--ppo", *ppo_dirs]
    if neat_logs:
        cmd += ["--neat", *neat_logs]
    if ppo_dirs or neat_logs:
        run(cmd, args.dry_run)
    for s in args.seeds:
        if "neat" not in args.algos:
            break
        d = os.path.join(args.out, "models", f"neat_s{s}")
        if args.dry_run or os.path.exists(os.path.join(d, "best_neat_genome.pkl")):
            run([py, "-m", "simulation.neat_topology", "--model", os.path.join(d, "best_neat_genome.pkl"),
                 "--log", os.path.join(d, "neat_log.csv"), "--out", os.path.join(args.out, f"neat_topology_s{s}.png")],
                args.dry_run)


# ---------------------------------------------------------------------------
# Podsumowanie
# ---------------------------------------------------------------------------
def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


def _ms(vals, digits=2, pct=False):
    vals = np.array([v for v in vals if not math.isnan(v)], dtype=float)
    if vals.size == 0:
        return "-"
    if pct:
        return f"{100 * vals.mean():.0f}%" + (f" ± {100 * vals.std():.0f}" if vals.size > 1 else "")
    return f"{vals.mean():.{digits}f}" + (f" ± {vals.std():.{digits}f}" if vals.size > 1 else "")


def summarize(out_dir: str) -> str:
    rows = []
    for name in ("eval.csv", "human.csv"):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            with open(path, newline="") as f:
                rows += list(csv.DictReader(f))
    if not rows:
        return "Brak wyników ewaluacji."

    # 1) średnie na model (jedno ziarno = jeden model), 2) średnia ± odch. std. między modelami
    per_model = defaultdict(list)
    for r in rows:
        per_model[(r["algo"], r["scenario"], _f(r["mu_scale"]), r["model"])].append(r)
    groups = defaultdict(list)
    for (algo, sc, mu, model), rs in per_model.items():
        groups[(algo, sc, mu)].append({
            "completed": np.mean([_f(r["completed"]) for r in rs]),
            "offtrack": np.mean([_f(r["offtrack"]) for r in rs]),
            "best_lap": np.nanmean([_f(r["best_lap_s"]) for r in rs]) if any(
                not math.isnan(_f(r["best_lap_s"])) for r in rs) else math.nan,
            "lap_frac": np.mean([_f(r["lap_fraction"]) for r in rs]),
            "speed": np.mean([_f(r["avg_speed_kph"]) for r in rs]),
            "sliding": np.mean([_f(r.get("sliding_frac")) for r in rs]),
        })

    lines = ["# Podsumowanie eksperymentów", "",
             "Wartości: średnia ± odchylenie standardowe między modelami (ziarnami); dla każdego modelu najpierw "
             "uśrednione przejazdy. *ukończone* = odsetek przejazdów z co najmniej jednym pełnym okrążeniem, "
             "*najl. okr.* = najlepszy czas okrążenia (tylko przejazdy z okrążeniem), *postęp* = postęp w "
             "okrążeniach, *poślizg* = udział czasu jazdy za szczytem charakterystyki opony.", "",
             "| metoda | trasa | μ × | modele | ukończone | wyjazdy | najl. okr. [s] | postęp [okr.] | śr. km/h | poślizg |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"ppo": 0, "neat": 1, "baseline": 2, "human": 3}
    for (algo, sc, mu) in sorted(groups, key=lambda k: (k[1], -k[2], order.get(k[0], 9))):
        g = groups[(algo, sc, mu)]
        lines.append(
            f"| {algo.upper()} | {sc} | {mu:g} | {len(g)} | {_ms([x['completed'] for x in g], pct=True)} | "
            f"{_ms([x['offtrack'] for x in g], pct=True)} | {_ms([x['best_lap'] for x in g])} | "
            f"{_ms([x['lap_frac'] for x in g])} | {_ms([x['speed'] for x in g], 1)} | "
            f"{_ms([x['sliding'] for x in g], pct=True)} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    p = argparse.ArgumentParser(description="Seria eksperymentów PPO vs NEAT")
    p.add_argument("--out", default="experiments/v2", help="Katalog na modele i wyniki serii")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--algos", nargs="+", default=["ppo", "neat"], choices=["ppo", "neat"])
    p.add_argument("--steps", type=int, default=1_500_000, help="Budżet kroków środowiska na jeden trening")
    p.add_argument("--max-time", type=float, default=None, metavar="MIN",
                   help="Zamiast budżetu kroków: ten sam limit czasu uczenia (minuty) dla obu metod")
    p.add_argument("--train", nargs="+", default=["track_02"],
                   help="Trasy treningowe (lub grupy: train, test, multitrack, all)")
    p.add_argument("--include-reverse", action="store_true", help="Trening także w przeciwnym kierunku tras")
    p.add_argument("--eval", nargs="+", default=DEFAULT_EVAL, help="Trasy ewaluacyjne (lub grupy)")
    p.add_argument("--eval-reverse", action="store_true", help="Ewaluacja także w przeciwnym kierunku tras")
    p.add_argument("--obs-noise", nargs="*", type=float, default=[],
                   help="Dodatkowa ewaluacja z szumem obserwacji o tych odchyleniach std (np. 0.03 0.06)")
    p.add_argument("--noise-eval", nargs="+", default=None,
                   help="Trasy do ewaluacji z szumem (domyślnie jak --eval)")
    p.add_argument("--save-trajectory", action="store_true",
                   help="Zapisz trajektorie przejazdów modeli pierwszego ziarna do <out>/traj")
    p.add_argument("--mu-scale", nargs="+", type=float, default=[1.0, 0.75, 0.5])
    p.add_argument("--episodes", type=int, default=5, help="Przejazdy ewaluacyjne na trasę i mnożnik μ")
    p.add_argument("--eval-max-steps", type=int, default=4000, help="Limit kroków przejazdu (4000 = 160 s)")
    p.add_argument("--workers", type=int, default=1,
                   help="Rdzenie dla jednego treningu (PPO: środowiska równoległe, NEAT: procesy)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Ile treningów/ewaluacji uruchamiać równolegle (łącznie rdzenie = jobs x workers)")
    p.add_argument("--baseline", action="store_true",
                   help="Dodaj do ewaluacji regulator referencyjny pure pursuit (algo=baseline)")
    p.add_argument("--action-mode", default="separate", choices=["separate", "combined"])
    p.add_argument("--ppo-ent-coef", type=float, default=0.01)
    p.add_argument("--neat-episodes", type=int, default=1, help="Przejazdy na genom na trasę (NEAT)")
    p.add_argument("--train-mu-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                   help="Trening z losowym mnożnikiem przyczepności w każdym epizodzie (obie metody)")
    p.add_argument("--mu-curriculum", type=float, default=None, metavar="START",
                   help="Curriculum przyczepności dla obu metod (start przy mnożniku START, np. 2.0)")
    p.add_argument("--curriculum-frac", type=float, default=0.5)
    p.add_argument("--resume", action="store_true", help="Pomiń treningi, które już się zakończyły")
    p.add_argument("--skip-train", action="store_true", help="Tylko ewaluacja, wykresy i podsumowanie")
    p.add_argument("--summarize-only", action="store_true", help="Tylko tabela z istniejącego eval.csv")
    p.add_argument("--dry-run", action="store_true", help="Wypisz polecenia bez uruchamiania")
    args = p.parse_args()
    # grupy tras (train, test, ...) rozwijane tutaj - regulator referencyjny przyjmuje tylko nazwy tras
    from simulation.scenarios import resolve_scenarios
    args.eval = resolve_scenarios(args.eval)
    if args.noise_eval:
        args.noise_eval = resolve_scenarios(args.noise_eval)

    os.makedirs(args.out, exist_ok=True)
    py = sys.executable
    n_train = len(args.seeds) * len(args.algos)
    if args.max_time and not args.skip_train and not args.summarize_only and args.jobs < n_train:
        print(f"[UWAGA] --max-time przy --jobs {args.jobs} < {n_train} treningów: część treningów ruszy później, "
              f"przy innym obciążeniu procesora, więc limity czasu nie będą w pełni porównywalne.")
    if not args.summarize_only:
        if not args.skip_train:
            train_all(args, py)
        evaluate_all(args, py)
        plots_all(args, py)
    if not args.dry_run:
        print("\n" + summarize(args.out))


if __name__ == "__main__":
    main()
