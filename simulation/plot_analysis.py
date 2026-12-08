"""
Generowanie wykresów wynikowych do analizy ewaluacji i zachowań agentów.

Przykłady:
    # 1. Krzywa degradacji trakcji (mu_scale) z eval.csv
    python -m simulation.plot_analysis traction --csv results/eval.csv --scenario track_02 --out results/traction.png

    # 2. Porównanie metryk behawioralnych (PPO vs NEAT vs Human)
    python -m simulation.plot_analysis behavior --csv results/eval.csv --scenario track_02 --out results/behavior.png

    # 3. Mapa trajektorii (heatmapa prędkości) na tle obrazu PNG toru
    python -m simulation.plot_analysis trajectory --scenario track_02 \
        --traj results/v2/traj/ppo_train_01_basic_mu1.00_ep0.csv results/v2/traj/neat_train_01_basic_mu1.00_ep0.csv \
        --labels PPO NEAT --out results/trajectories.png

Pliki wejściowe: CSV z simulation.evaluate (--out) i trajektorie z simulation.evaluate --save-trajectory.
--scenario przyjmuje nazwę wariantu z kolumny scenario (np. test_02_grip_traps albo test_02_grip_traps_rev).
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from PIL import Image

from simulation.scenarios import ASSETS_DIR, SCENARIOS

ALGO_COLORS = {"ppo": "#2a6fdb", "neat": "#e07b00", "human": "#2a9d8f", "baseline": "#7a7a7a"}


def _noise(r) -> float:
    """Szum obserwacji z wiersza CSV (pliki sprzed multitrack-env nie mają tej kolumny)."""
    v = r.get("obs_noise")
    return float(v) if v not in (None, "") else 0.0


def _track_name(variant: str) -> str:
    """Nazwa trasy z nazwy wariantu ('x_rev' -> 'x')."""
    return variant[:-4] if variant.endswith("_rev") and variant[:-4] in SCENARIOS else variant


def _read_csv(path: str):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_traction(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r for r in _read_csv(args.csv)
        if r["scenario"] == args.scenario and _noise(r) == 0.0
    ]
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["algo"]][float(r["mu_scale"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for algo, by_mu in sorted(grouped.items()):
        mus = sorted(by_mu.keys(), reverse=True)
        comp = [100.0 * np.mean([float(r["completed"]) for r in by_mu[m]]) for m in mus]
        laps = []
        for m in mus:
            vals = [float(r["best_lap_s"]) for r in by_mu[m] if r["best_lap_s"] not in ("", "nan")]
            laps.append(float(np.median(vals)) if vals else np.nan)

        color = ALGO_COLORS.get(algo, "#555")
        axes[0].plot(mus, comp, marker="o", lw=2, color=color, label=algo.upper())
        axes[1].plot(mus, laps, marker="o", lw=2, color=color, label=algo.upper())

    for ax in axes:
        ax.invert_xaxis()
        ax.set_xlabel("Mnożnik przyczepności (mu_scale)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Ukończone przejazdy [%]")
    axes[0].set_ylim(-5, 105)
    axes[1].set_ylabel("Mediana najlepszego okrążenia [s]")
    fig.suptitle(f"Odporność na degradację przyczepności ({args.scenario})")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Zapisano wykres: {args.out}")


def plot_behavior(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        r for r in _read_csv(args.csv)
        if r["scenario"] == args.scenario
        and abs(float(r["mu_scale"]) - args.mu_scale) < 1e-6
        and _noise(r) == 0.0
    ]
    by_algo = defaultdict(list)
    for r in rows:
        by_algo[r["algo"]].append(r)

    metrics = [
        ("steer_jerk", "Szarpanie kierownicą (średnie |Δsteer|)"),
        ("mean_slip", "Średni poślizg boczny |v_y| [m/s]"),
        ("lidar_min_p05_m", "Margines od krawędzi (5. perc.) [m]"),
        ("brake_pct", "Udział czasu hamowania [%]"),
    ]
    algos = sorted(by_algo.keys())

    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4.2))
    for ax, (key, title) in zip(axes, metrics):
        means, stds, colors = [], [], []
        for a in algos:
            vals = [float(r[key]) for r in by_algo[a] if r.get(key) not in (None, "", "nan")]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals)) if vals else 0.0)
            colors.append(ALGO_COLORS.get(a, "#666"))
        x = np.arange(len(algos))
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([a.upper() for a in algos])
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Analiza stylu jazdy ({args.scenario}, mu x{args.mu_scale:.2f})")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Zapisano wykres: {args.out}")


def plot_trajectory(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    sc = SCENARIOS[_track_name(args.scenario)]
    img = np.array(Image.open(os.path.join(ASSETS_DIR, sc.image)).convert("RGB"))
    n = len(args.traj)
    labels = args.labels if args.labels and len(args.labels) == n else [
        os.path.splitext(os.path.basename(t))[0] for t in args.traj
    ]

    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5.2), squeeze=False)
    vmax = 0.0
    loaded = []
    for path in args.traj:
        rows = _read_csv(path)
        x = np.array([float(r["x"]) * sc.ppm for r in rows])
        y = np.array([float(r["y"]) * sc.ppm for r in rows])
        spd = np.array([float(r["speed_kph"]) for r in rows])
        vmax = max(vmax, float(np.max(spd)) if len(spd) else 0.0)
        loaded.append((x, y, spd))

    norm = plt.Normalize(0.0, max(vmax, 10.0))
    last_lc = None
    for idx, ((x, y, spd), lbl) in enumerate(zip(loaded, labels)):
        ax = axes[0, idx]
        ax.imshow(img)
        if len(x) >= 2:
            pts = np.column_stack([x, y]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap="turbo", norm=norm, linewidth=2.2)
            lc.set_array(spd[:-1])
            ax.add_collection(lc)
            last_lc = lc
        ax.set_title(lbl)
        ax.axis("off")

    if last_lc is not None:
        cbar = fig.colorbar(last_lc, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02)
        cbar.set_label("Prędkość [km/h]")

    fig.suptitle(f"Porównanie trajektorii i profilu prędkości ({args.scenario})")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Zapisano mapę trajektorii: {args.out}")


def main():
    p = argparse.ArgumentParser(description="Wykresy analizy ewaluacji")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("traction")
    p1.add_argument("--csv", required=True)
    p1.add_argument("--scenario", default="track_02")
    p1.add_argument("--out", default="results/traction.png")

    p2 = sub.add_parser("behavior")
    p2.add_argument("--csv", required=True)
    p2.add_argument("--scenario", default="track_02")
    p2.add_argument("--mu-scale", type=float, default=1.0)
    p2.add_argument("--out", default="results/behavior.png")

    p3 = sub.add_parser("trajectory")
    p3.add_argument("--scenario", required=True,
                    choices=sorted(SCENARIOS) + sorted(f"{k}_rev" for k in SCENARIOS))
    p3.add_argument("--traj", nargs="+", required=True)
    p3.add_argument("--labels", nargs="*", default=None)
    p3.add_argument("--out", default="results/trajectories.png")

    args = p.parse_args()
    if args.cmd == "traction":
        plot_traction(args)
    elif args.cmd == "behavior":
        plot_behavior(args)
    elif args.cmd == "trajectory":
        plot_trajectory(args)


if __name__ == "__main__":
    main()