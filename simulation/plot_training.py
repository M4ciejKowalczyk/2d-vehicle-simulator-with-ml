"""
Krzywe uczenia PPO i NEAT na jednym wykresie (oś X: kroki środowiska oraz czas treningu).

    python -m simulation.plot_training --ppo models/ppo_track_02 --neat models/neat_log.csv --out results/curves.png

PPO:  eval_log.csv z train_ppo.py (deterministyczny przejazd co --eval-every kroków)
NEAT: neat_log.csv z train_neat.py (najlepszy osobnik każdej generacji)
Oś Y: postęp wzdłuż toru w epizodzie treningowym [m] (ta sama miara dla obu metod).
"""
from __future__ import annotations

import argparse
import csv
import os


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ppo", nargs="*", default=[], help="Katalogi z eval_log.csv (można podać kilka przebiegów)")
    p.add_argument("--neat", nargs="*", default=[], help="Pliki neat_log.csv")
    p.add_argument("--lap-length", type=float, default=None, help="Długość okrążenia [m] - pozioma linia pomocnicza")
    p.add_argument("--out", default="results/training_curves.png")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    colors = {"ppo": "#2a6fdb", "neat": "#e07b00"}

    for i, d in enumerate(args.ppo):
        rows = read_csv(os.path.join(d, "eval_log.csv"))
        x = [int(r["timesteps"]) for r in rows]
        t = [float(r["time_s"]) / 60 for r in rows]
        y = [float(r["progress_m"]) for r in rows]
        label = "PPO" + (f" ({os.path.basename(os.path.normpath(d))})" if len(args.ppo) > 1 else "")
        axes[0].plot(x, y, color=colors["ppo"], alpha=1.0 if i == 0 else 0.5, label=label)
        axes[1].plot(t, y, color=colors["ppo"], alpha=1.0 if i == 0 else 0.5, label=label)

    neat_colors = ["#e07b00", "#b5179e", "#2a9d8f", "#6a4c93"]
    for i, path in enumerate(args.neat):
        rows = read_csv(path)
        x = [int(r["cum_env_steps"]) for r in rows]
        t = [float(r["cum_time_s"]) / 60 for r in rows]
        y = [float(r["best_progress_m"]) for r in rows]
        name = os.path.splitext(os.path.basename(path))[0]
        if name == "neat_log":
            name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        label = "NEAT (najlepszy osobnik)" + (f" - {name}" if len(args.neat) > 1 else "")
        c = neat_colors[i % len(neat_colors)]
        axes[0].plot(x, y, color=c, label=label)
        axes[1].plot(t, y, color=c, label=label)

    for ax in axes:
        if args.lap_length:
            for k in range(1, 6):
                ax.axhline(k * args.lap_length, color="#999", lw=0.6, ls="--")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0].set_xlabel("kroki środowiska")
    axes[1].set_xlabel("czas treningu [min]")
    axes[0].set_ylabel("postęp wzdłuż toru w epizodzie [m]")
    fig.suptitle("Krzywe uczenia: PPO vs NEAT")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Zapisano {args.out}")


if __name__ == "__main__":
    main()
