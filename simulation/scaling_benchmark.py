"""
Skalowanie treningu PPO i NEAT z liczbą rdzeni procesora przy tym samym limicie czasu.

Dla każdej liczby rdzeni k (--cores) uruchamiany jest trening z limitem czasu --max-time:
    PPO:  --n-envs k   (k środowisk w osobnych procesach; aktualizacje sieci w procesie głównym, 1 wątek)
    NEAT: --workers k  (populacja oceniana w k procesach; ewolucja bez zmian)
Treningi wykonywane są kolejno (każdy ma cały procesor dla siebie), potem każdy model oceniany jest na
trasie treningowej (simulation.evaluate). Na koniec powstają:
    <out>/scaling.csv   - kroki środowiska, kroki/s, przyspieszenie S(k) = (kroki/s)(k) / (kroki/s)(1),
                          efektywność S(k)/k, najlepszy postęp w treningu, wynik oceny
    <out>/scaling.png   - przyspieszenie względem 1 rdzenia (z linią idealnego skalowania) i postęp na trasie

Uwaga: w PPO liczba środowisk jest też hiperparametrem (rollout k x n_steps kroków), więc dla k > 1 zmienia się
nie tylko szybkość, ale i przebieg uczenia. W NEAT liczba procesów nie zmienia algorytmu.

Uruchomienie (z katalogu głównego repozytorium; komputer nie powinien wykonywać w tym czasie innych obliczeń):
    python -m simulation.scaling_benchmark --cores 1 2 4 8 --max-time 4 --out experiments/skalowanie
    python -m simulation.scaling_benchmark --out experiments/skalowanie --plot-only
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

FIELDS = ["algo", "cores", "repeat", "train_time_s", "env_steps", "steps_per_s", "speedup", "efficiency",
          "train_best_progress_m", "eval_completed", "eval_progress_m", "eval_best_lap_s"]


def run(cmd, dry):
    print("\n$ " + " ".join(cmd), flush=True)
    if dry:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"   ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


def run_dir(out, algo, k, r):
    return os.path.join(out, "models", f"{algo}_c{k}_r{r}")


def model_path(d, algo):
    return os.path.join(d, "best_model.zip" if algo == "ppo" else "best_neat_genome.pkl")


def train_cmd(py, args, algo, k, r, d):
    common = ["--max-time", str(args.max_time), "--render-every", "0", "--seed", str(args.seed + r),
              "--save-dir", d, "--scenario", args.scenario]
    if algo == "ppo":
        return [py, "-m", "simulation.train_ppo", "--n-envs", str(k), *common]
    return [py, "-m", "simulation.train_neat", "--workers", str(k), "--gens", "100000", "--randomize-spawn",
            "--no-history", *common]


def _best(path, key):
    with open(path, newline="") as f:
        vals = [float(r[key]) for r in csv.DictReader(f) if r.get(key) not in (None, "", "nan")]
    return max(vals) if vals else float("nan")


def _mean(vals):
    vals = [v for v in vals if v == v]
    return sum(vals) / len(vals) if vals else float("nan")


def collect(args):
    rows = []
    for algo in args.algos:
        for k in args.cores:
            for r in range(args.repeats):
                d = run_dir(args.out, algo, k, r)
                info_path = os.path.join(d, "run_info.json")
                if not os.path.exists(info_path):
                    continue
                with open(info_path) as f:
                    info = json.load(f)
                steps = info["timesteps_done"] if algo == "ppo" else info["env_steps_done"]
                t = info["train_time_s"]
                if algo == "ppo":
                    best = _best(os.path.join(d, "eval_log.csv"), "progress_m")
                else:
                    best = _best(os.path.join(d, "neat_log.csv"), "best_progress_m")
                ev = os.path.join(d, "eval.csv")
                comp = prog = lap = float("nan")
                if os.path.exists(ev):
                    with open(ev, newline="") as f:
                        er = list(csv.DictReader(f))
                    comp = _mean([float(x["completed"]) for x in er])
                    prog = _mean([float(x["progress_m"]) for x in er])
                    lap = _mean([float(x["best_lap_s"]) for x in er if x["best_lap_s"] not in ("", "nan")])
                rows.append(dict(algo=algo, cores=k, repeat=r, train_time_s=t, env_steps=steps,
                                 steps_per_s=steps / t, train_best_progress_m=best, eval_completed=comp,
                                 eval_progress_m=prog, eval_best_lap_s=lap))
    # przyspieszenie względem średniej przepustowości przy 1 rdzeniu
    for algo in args.algos:
        base = _mean([x["steps_per_s"] for x in rows if x["algo"] == algo and x["cores"] == 1])
        for x in rows:
            if x["algo"] == algo:
                x["speedup"] = x["steps_per_s"] / base if base == base else float("nan")
                x["efficiency"] = x["speedup"] / x["cores"]
    return rows


def write_and_plot(rows, args):
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "scaling.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for x in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()})

    print(f"\n{'metoda':<6}{'rdzenie':>8}{'kroki':>12}{'kroki/s':>10}{'S(k)':>7}{'S(k)/k':>8}"
          f"{'najl. postęp tr. [m]':>22}{'ocena: ukończ.':>16}{'postęp [m]':>12}")
    for x in rows:
        print(f"{x['algo'].upper():<6}{x['cores']:>8}{x['env_steps']:>12,d}{x['steps_per_s']:>10.0f}"
              f"{x['speedup']:>7.2f}{x['efficiency']:>8.2f}{x['train_best_progress_m']:>22.0f}"
              f"{100 * x['eval_completed']:>15.0f}%{x['eval_progress_m']:>12.0f}")
    print(f"\nWyniki: {csv_path}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ppo": "#2a6fdb", "neat": "#e07b00"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    kmax = max(args.cores)
    axes[0].plot([1, kmax], [1, kmax], "--", color="#999", label="skalowanie idealne")
    for algo in args.algos:
        ks = sorted({x["cores"] for x in rows if x["algo"] == algo})
        sp = [_mean([x["speedup"] for x in rows if x["algo"] == algo and x["cores"] == k]) for k in ks]
        pr = [_mean([x["eval_progress_m"] for x in rows if x["algo"] == algo and x["cores"] == k]) for k in ks]
        axes[0].plot(ks, sp, marker="o", lw=2, color=colors.get(algo), label=algo.upper())
        axes[1].plot(ks, pr, marker="o", lw=2, color=colors.get(algo), label=algo.upper())
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(args.cores)
        ax.set_xticklabels([str(k) for k in args.cores])
        ax.set_xlabel("Liczba rdzeni")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Przyspieszenie (kroki/s względem 1 rdzenia)")
    axes[1].set_ylabel(f"Postęp w ocenie na {args.scenario} [m]")
    fig.suptitle(f"Skalowanie treningu z liczbą rdzeni (limit czasu {args.max_time:g} min)")
    fig.tight_layout()
    png = os.path.join(args.out, "scaling.png")
    fig.savefig(png, dpi=150)
    print(f"Wykres: {png}")


def main():
    p = argparse.ArgumentParser(description="Skalowanie PPO i NEAT z liczbą rdzeni przy stałym limicie czasu")
    p.add_argument("--cores", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--algos", nargs="+", default=["ppo", "neat"], choices=["ppo", "neat"])
    p.add_argument("--max-time", type=float, default=4.0, help="Limit czasu treningu [min]")
    p.add_argument("--repeats", type=int, default=1, help="Powtórzenia (kolejne ziarna) każdej konfiguracji")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scenario", default="track_02")
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--out", default="experiments/skalowanie")
    p.add_argument("--resume", action="store_true", help="Pomiń konfiguracje z zakończonym treningiem")
    p.add_argument("--plot-only", action="store_true", help="Tylko tabela i wykres z istniejących wyników")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    py = sys.executable

    if not args.plot_only:
        for r in range(args.repeats):
            for k in args.cores:
                for algo in args.algos:
                    d = run_dir(args.out, algo, k, r)
                    if args.resume and os.path.exists(os.path.join(d, "run_info.json")):
                        print(f"[pomijam] {d}")
                        continue
                    run(train_cmd(py, args, algo, k, r, d), args.dry_run)
                    mp = model_path(d, algo)
                    ev = os.path.join(d, "eval.csv")
                    if not args.dry_run and os.path.exists(ev):
                        os.remove(ev)
                    run([py, "-m", "simulation.evaluate", "--algo", algo, "--model", mp, "--scenario",
                         args.scenario, "--episodes", str(args.eval_episodes), "--randomize-spawn",
                         "--out", ev], args.dry_run)
    if not args.dry_run:
        write_and_plot(collect(args), args)


if __name__ == "__main__":
    main()
