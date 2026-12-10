"""
Krzywe uczenia PPO i NEAT na jednym wykresie (oś X: kroki środowiska oraz czas treningu).

    python -m simulation.plot_training --ppo models/ppo_track_02 --neat models/neat_track_02/neat_log.csv
    # kilka ziaren: średnia ± odchylenie standardowe (krzywe interpolowane na wspólną siatkę kroków)
    python -m simulation.plot_training --ppo models/exp/ppo_s0 models/exp/ppo_s1 models/exp/ppo_s2 \
        --neat models/exp/neat_s0/neat_log.csv models/exp/neat_s1/neat_log.csv --aggregate --out results/curves.png

PPO:  eval_log.csv z train_ppo.py (deterministyczny przejazd co --eval-every kroków)
NEAT: neat_log.csv z train_neat.py (najlepszy osobnik każdej generacji)
Oś Y: postęp wzdłuż toru w epizodzie [m] albo w okrążeniach (--metric lap_frac; przy kilku trasach).
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_ppo(d, metric):
    rows = read_csv(os.path.join(d, "eval_log.csv"))
    x = np.array([int(r["timesteps"]) for r in rows], dtype=float)
    t = np.array([float(r["time_s"]) / 60 for r in rows])
    key = "lap_frac" if metric == "lap_frac" and rows and "lap_frac" in rows[0] else "progress_m"
    y = np.array([float(r[key]) for r in rows])
    return x, t, y


def load_neat(path, metric):
    rows = read_csv(path)
    x = np.array([int(r["cum_env_steps"]) for r in rows], dtype=float)
    t = np.array([float(r["cum_time_s"]) / 60 for r in rows])
    key = "best_lap_frac" if metric == "lap_frac" and rows and "best_lap_frac" in rows[0] else "best_progress_m"
    y = np.array([float(r[key]) for r in rows])
    return x, t, y


def run_label(path):
    name = os.path.basename(os.path.normpath(path))
    if name in ("neat_log.csv", "eval_log.csv"):
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return name


def plot_group(axes, runs, color, label, aggregate):
    if not runs:
        return
    if aggregate and len(runs) > 1:
        x_max = min(r[0][-1] for r in runs)
        grid = np.linspace(0, x_max, 200)
        ys = np.array([np.interp(grid, r[0], np.maximum.accumulate(r[2])) for r in runs])
        mean, std = ys.mean(0), ys.std(0)
        axes[0].plot(grid, mean, color=color, label=f"{label}, średnia z {len(runs)} przebiegów")
        axes[0].fill_between(grid, mean - std, mean + std, color=color, alpha=0.2)
        for x, t, y in runs:
            axes[1].plot(t, y, color=color, alpha=0.5)
        axes[1].plot([], [], color=color, label=label)
    else:
        for i, (x, t, y) in enumerate(runs):
            alpha = 1.0 if i == 0 else 0.55
            axes[0].plot(x, y, color=color, alpha=alpha, label=label if i == 0 else None)
            axes[1].plot(t, y, color=color, alpha=alpha, label=label if i == 0 else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ppo", nargs="*", default=[], help="Katalogi z eval_log.csv (można podać kilka przebiegów)")
    p.add_argument("--neat", nargs="*", default=[], help="Pliki neat_log.csv")
    p.add_argument("--metric", default="progress", choices=["progress", "lap_frac"])
    p.add_argument("--aggregate", action="store_true",
                   help="Średnia ± odch. std. przebiegów (najlepszy dotychczasowy wynik, wspólna siatka kroków)")
    p.add_argument("--lap-length", type=float, default=None, help="Długość okrążenia [m] - pozioma linia pomocnicza")
    p.add_argument("--out", default="results/training_curves.png")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    ppo_runs = [load_ppo(d, args.metric) for d in args.ppo]
    neat_runs = [load_neat(f, args.metric) for f in args.neat]
    plot_group(axes, ppo_runs, "#2a6fdb", "PPO", args.aggregate)
    plot_group(axes, neat_runs, "#e07b00", "NEAT (najlepszy osobnik)", args.aggregate)

    ymax = axes[0].get_ylim()[1]
    for ax in axes:
        step = args.lap_length if (args.lap_length and args.metric == "progress") else (
            1.0 if args.metric == "lap_frac" else None)
        if step:
            for k in range(1, 20):
                if k * step < ymax:
                    ax.axhline(k * step, color="#999", lw=0.6, ls="--")
        ax.set_ylim(top=ymax)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9.5)
    if args.aggregate:
        axes[0].set_title("średnia $\\pm$ odch. std., najlepszy dotychczasowy wynik", fontsize=10.5)
        axes[1].set_title("poszczególne przebiegi", fontsize=10.5)
    axes[0].set_xlabel("kroki środowiska")
    axes[1].set_xlabel("czas treningu [min]")
    axes[0].set_ylabel("postęp w epizodzie [okrążenia]" if args.metric == "lap_frac"
                       else "postęp wzdłuż toru w epizodzie [m]")
    fig.suptitle("Krzywe uczenia: PPO vs NEAT")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Zapisano {args.out}")


if __name__ == "__main__":
    main()
