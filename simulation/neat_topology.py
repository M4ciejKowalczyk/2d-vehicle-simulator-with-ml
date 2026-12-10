"""
Analiza topologii sieci wyewoluowanych przez NEAT (materiał do rozdziału o wynikach).

    # rysunek sieci najlepszego genomu + lista wykorzystywanych wejść
    python -m simulation.neat_topology --model models/neat_track_02/best_neat_genome.pkl \
        --out results/neat_topology.png

    # dodatkowo przebieg złożoności sieci w kolejnych generacjach (z neat_log.csv)
    python -m simulation.neat_topology --model models/neat_track_02/best_neat_genome.pkl \
        --log models/neat_track_02/neat_log.csv --out results/neat_topology.png

Rysunek: wejścia po lewej (podpisane), wyjścia po prawej, neurony ukryte pośrodku (warstwy wg najdłuższej
ścieżki od wejść). Kolor połączenia: niebieski = waga dodatnia, czerwony = ujemna; grubość ~ |waga|.
Wyłączone połączenia i wejścia bez połączeń są pomijane / wyszarzone.
Rysowanie wyłącznie w matplotlib (bez Graphviz).
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
from collections import defaultdict

from simulation.engine.sensors import Sensor
from simulation.train_neat import DEFAULT_CONFIG, genome_action_mode, load_config

OUTPUT_NAMES = {"separate": ["skręt", "gaz", "hamulec"], "combined": ["skręt", "gaz/hamulec"]}
EGO_NAMES = ["v_x", "v_y", "prędkość obrotu", "μ pod autem", "nachylenie", "kąt skrętu kół"]


def input_names() -> list[str]:
    """Nazwy 29 wejść w kolejności wektora obserwacji CarEnv."""
    s = Sensor()
    import numpy as np

    rays = [f"promień {int(round(a))}°" for a in np.degrees(s.ray_angles_rel)]
    probes = [f"{int(round(a))}°/{d:.0f} m" for a, d in zip(np.degrees(s.probe_angles_rel), s.probe_dists)]
    return rays + [f"μ sonda {p}" for p in probes] + [f"nachyl. sonda {p}" for p in probes] + EGO_NAMES


def genome_summary(genome, config) -> dict:
    gc = config.genome_config
    inputs = list(gc.input_keys)
    outputs = list(gc.output_keys)
    enabled = [(k, c) for k, c in genome.connections.items() if c.enabled]
    used_inputs = sorted({k[0] for k, _ in enabled if k[0] in inputs}, reverse=True)
    hidden = [n for n in genome.nodes if n not in outputs]
    return {"inputs": inputs, "outputs": outputs, "hidden": hidden, "enabled": enabled,
            "used_inputs": used_inputs}


def layer_positions(summary):
    """Warstwa = najdłuższa ścieżka od wejść (sieć feed-forward)."""
    inputs, outputs, hidden = summary["inputs"], summary["outputs"], summary["hidden"]
    preds = defaultdict(list)
    for (a, b), _ in summary["enabled"]:
        preds[b].append(a)
    depth = {k: 0 for k in inputs}

    def get_depth(n, stack=()):
        if n in depth:
            return depth[n]
        if n in stack:  # zabezpieczenie (nie powinno wystąpić przy feed_forward = True)
            return 1
        d = 1 + max([get_depth(p, stack + (n,)) for p in preds[n]] or [0])
        depth[n] = d
        return d

    for n in hidden:
        get_depth(n)
    max_hidden = max([depth[n] for n in hidden] or [0])
    out_layer = max_hidden + 1
    for n in outputs:
        depth[n] = out_layer
    return depth, out_layer


def draw(genome, config, out_path, log_path=None, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = genome_summary(genome, config)
    names_in = input_names()
    depth, out_layer = layer_positions(summary)
    inputs, outputs, hidden = summary["inputs"], summary["outputs"], summary["hidden"]

    pos = {}
    for i, k in enumerate(inputs):  # klucze wejść: -1, -2, ..., -28
        pos[k] = (0.0, -i)
    n_in = len(inputs)
    by_layer = defaultdict(list)
    for n in hidden:
        by_layer[depth[n]].append(n)
    for layer, nodes in by_layer.items():
        for j, n in enumerate(sorted(nodes)):
            pos[n] = (layer / out_layer, -(j + 1) * n_in / (len(nodes) + 1))
    for j, k in enumerate(outputs):
        pos[k] = (1.0, -(j + 1) * n_in / (len(outputs) + 1))

    ncols = 2 if log_path else 1
    fig, axes = plt.subplots(1, ncols, figsize=(9.5 if log_path else 6.5, 6.8),
                             gridspec_kw={"width_ratios": [3, 2]} if log_path else None)
    ax = axes[0] if log_path else axes
    weights = [abs(c.weight) for _, c in summary["enabled"]] or [1.0]
    wmax = max(weights)
    for (a, b), c in summary["enabled"]:
        if a not in pos or b not in pos:
            continue
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color="#2a6fdb" if c.weight > 0 else "#d1495b",
                lw=0.4 + 2.6 * abs(c.weight) / wmax, alpha=0.75, zorder=1)

    used = set(summary["used_inputs"])
    for i, k in enumerate(inputs):
        x, y = pos[k]
        ax.scatter([x], [y], s=40, color="#333" if k in used else "#ccc", zorder=2)
        ax.text(x - 0.02, y, names_in[i] if i < len(names_in) else str(k), ha="right", va="center",
                fontsize=9, color="#222" if k in used else "#aaa")
    for n in hidden:
        ax.scatter(*pos[n], s=90, color="#f4a261", edgecolor="#333", zorder=3)
    for j, k in enumerate(outputs):
        x, y = pos[k]
        ax.scatter([x], [y], s=120, color="#2a9d8f", edgecolor="#333", zorder=3)
        out_names = OUTPUT_NAMES[genome_action_mode(genome)]
        ax.text(x + 0.02, y, out_names[j] if j < len(out_names) else str(k), ha="left", va="center",
                fontsize=11, fontweight="bold")
    ax.set_xlim(-0.45, 1.2)
    ax.axis("off")
    n_nodes, n_conns = genome.size()
    ax.set_title(title or f"Topologia NEAT\nneurony ukryte: {len(hidden)}, aktywne połączenia: {n_conns}, "
                          f"wykorzystane wejścia: {len(used)}/{n_in}", fontsize=10.5)

    if log_path:
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        gens = [int(r["generation"]) for r in rows]
        ax2 = axes[1]
        if rows and "best_hidden" in rows[0]:
            ax2.plot(gens, [float(r["best_hidden"]) for r in rows], label="neurony ukryte (najlepszy)",
                     color="#f4a261")
            ax2.plot(gens, [float(r["mean_hidden"]) for r in rows], label="neurony ukryte (średnio)",
                     color="#f4a261", ls="--")
            ax3 = ax2.twinx()
            ax3.plot(gens, [float(r["best_conns"]) for r in rows], label="połączenia (najlepszy)", color="#264653")
            ax3.plot(gens, [float(r["mean_conns"]) for r in rows], label="połączenia (średnio)", color="#264653",
                     ls="--")
            ax3.set_ylabel("aktywne połączenia")
            h1, l1 = ax2.get_legend_handles_labels()
            h2, l2 = ax3.get_legend_handles_labels()
            ax3.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1,
                       framealpha=1.0)
        ax2.set_xlabel("generacja")
        ax2.set_ylabel("neurony ukryte")
        ax2.set_title("Złożoność sieci\nw kolejnych generacjach", fontsize=10.5)
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Rysunek i statystyki topologii genomu NEAT")
    ap.add_argument("--model", required=True, help="Plik .pkl z genomem")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--log", default=None, help="neat_log.csv - dodaje wykres złożoności w generacjach")
    ap.add_argument("--out", default="results/neat_topology.png")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        genome = pickle.load(f)
    config = load_config(args.config, genome_action_mode(genome))
    summary = draw(genome, config, args.out, args.log)
    names = input_names()
    used = [names[-k - 1] for k in sorted(summary["used_inputs"], reverse=True)]
    unused = [names[i] for i in range(len(names)) if -(i + 1) not in summary["used_inputs"]]
    print(f"Neurony ukryte: {len(summary['hidden'])}, aktywne połączenia: {len(summary['enabled'])}")
    print(f"Wykorzystane wejścia ({len(used)}): {', '.join(used)}")
    print(f"Niewykorzystane wejścia ({len(unused)}): {', '.join(unused) or '-'}")
    print(f"Zapisano {args.out}")


if __name__ == "__main__":
    main()
