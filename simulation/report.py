"""
Tabele LaTeX i wykresy do rozdziału z badaniami na podstawie wyników serii eksperymentów.

    python -m simulation.report --series A=experiments/v2 B=experiments/v2_mu --out results/raport

Wejście: katalogi serii z plikiem eval.csv (z simulation.run_experiments). Seria A może zawierać też
wyniki regulatora referencyjnego (algo=baseline).
Wyjście (w --out):
    tab_referencyjna.tex  - trasa referencyjna przy mu x1: ukończone, czasy okrążeń, prędkość, poślizg
    tab_trakcja.tex       - odsetek ukończonych przejazdów: trasa x mnożnik mu x metoda x seria
    tab_generalizacja.tex - trasy spoza treningu przy mu x1
    trakcja.png           - odsetek ukończonych przejazdów w funkcji mnożnika mu (średnio po trasach)
    czasy_okrazen.png     - najlepsze czasy okrążeń na trasie referencyjnej (punkty = ziarna)
    podsumowanie.json     - liczby użyte w tabelach (do cytowania w tekście)
Wartości: średnia ± odchylenie standardowe między modelami (ziarnami); dla każdego modelu najpierw
uśrednione przejazdy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

NAMES = {"ppo": "PPO", "neat": "NEAT", "baseline": "regulator", "human": "człowiek"}
TRACK_TEX = {"track_02": "\\texttt{track\\_02}", "track_02_zones": "\\texttt{track\\_02\\_zones}",
             "track_01": "\\texttt{track\\_01}", "gen_03": "\\texttt{gen\\_03}", "gen_04": "\\texttt{gen\\_04}"}


def f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


def load(series):
    """Zwraca listę wierszy z dodaną kolumną 'series'."""
    rows = []
    for label, d in series:
        path = os.path.join(d, "eval.csv")
        if not os.path.exists(path):
            print(f"[brak] {path}")
            continue
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                r["series"] = label
                rows.append(r)
    return rows


def per_model(rows):
    """(series, algo, scenario, mu, model) -> uśrednione miary przejazdów."""
    g = defaultdict(list)
    for r in rows:
        g[(r["series"], r["algo"], r["scenario"], f(r["mu_scale"]), r["model"])].append(r)
    out = {}
    for k, rs in g.items():
        bl = [f(r["best_lap_s"]) for r in rs]
        bl = [x for x in bl if not math.isnan(x)]
        out[k] = {
            "completed": float(np.mean([f(r["completed"]) for r in rs])),
            "offtrack": float(np.mean([f(r["offtrack"]) for r in rs])),
            "best_lap": float(np.mean(bl)) if bl else math.nan,
            "lap_frac": float(np.mean([f(r["lap_fraction"]) for r in rs])),
            "speed": float(np.mean([f(r["avg_speed_kph"]) for r in rs])),
            "sliding": float(np.mean([f(r.get("sliding_frac")) for r in rs])),
        }
    return out


def agg(pm, series, algo, scenario, mu, key):
    vals = [v[key] for (s, a, sc, m, _), v in pm.items()
            if s == series and a == algo and sc == scenario and abs(m - mu) < 1e-9]
    vals = [x for x in vals if not math.isnan(x)]
    if not vals:
        return math.nan, math.nan, 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def fmt(ms, digits=1, pct=False):
    mean, std, n = ms
    if math.isnan(mean):
        return "--"
    if pct:
        return f"{100 * mean:.0f}" + (f" $\\pm$ {100 * std:.0f}" if n > 1 else "") + "\\%"
    s = f"{mean:.{digits}f}".replace(".", "{,}")
    if n > 1 and std > 0:
        s += f" $\\pm$ {std:.{digits}f}".replace(".", "{,}")
    return s


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def training_stats(series_dir):
    """Statystyki treningu każdego przebiegu: czas, kroki do pierwszego okrążenia, rozmiar sieci."""
    out = []
    models = os.path.join(series_dir, "models")
    if not os.path.isdir(models):
        return out
    for name in sorted(os.listdir(models)):
        d = os.path.join(models, name)
        algo, _, seed = name.partition("_s")
        if algo == "ppo":
            info = json.load(open(os.path.join(d, "run_info.json"))) if os.path.exists(
                os.path.join(d, "run_info.json")) else {}
            log = _read_csv(os.path.join(d, "eval_log.csv"))
            first = next((f(r["timesteps"]) for r in log if f(r["lap_frac"]) >= 1.0), math.nan)
            minutes = f(info.get("train_time_s")) / 60 if info.get("train_time_s") else (
                f(log[-1]["time_s"]) / 60 if log else math.nan)
            # sieć polityki (aktor) MLP 29-64-64-3: wagi i progi
            h = int(info.get("hidden", 64))
            params = 29 * h + h + h * h + h + h * 3 + 3
            out.append(dict(algo="ppo", seed=seed, minutes=minutes, first_lap=first, params=params,
                            hidden=2 * h, inputs=29))
        elif algo == "neat":
            log = _read_csv(os.path.join(d, "neat_log.csv"))
            if not log:
                continue
            first = next((f(r["cum_env_steps"]) for r in log if f(r.get("best_lap_frac")) >= 1.0), math.nan)
            minutes = f(log[-1]["cum_time_s"]) / 60
            conns = hidden = inputs = math.nan
            gpath = os.path.join(d, "best_neat_genome.pkl")
            if os.path.exists(gpath):
                try:
                    import pickle
                    from simulation.neat_topology import DEFAULT_CONFIG, genome_summary
                    from simulation.train_neat import genome_action_mode, load_config
                    with open(gpath, "rb") as fh:
                        genome = pickle.load(fh)
                    cfg = load_config(DEFAULT_CONFIG, genome_action_mode(genome))
                    sm = genome_summary(genome, cfg)
                    conns, hidden, inputs = len(sm["enabled"]), len(sm["hidden"]), len(sm["used_inputs"])
                except Exception as e:  # noqa: BLE001 - statystyka pomocnicza
                    print(f"[topologia] {gpath}: {e}")
            out.append(dict(algo="neat", seed=seed, minutes=minutes, first_lap=first,
                            params=conns + hidden + 3 if not math.isnan(conns) else math.nan,
                            conns=conns, hidden=hidden, inputs=inputs))
    return out


def _ms(vals):
    vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return math.nan, math.nan, 0
    return float(np.mean(vals)), float(np.std(vals)), len(vals)


def training_table(series, labels, out_dir, summary):
    lines = ["\\begin{tabular}{l l c c c c c}", "\\toprule",
             "\\textbf{Metoda} & \\textbf{Seria} & \\textbf{Czas [min]} & "
             "\\textbf{1. okrążenie [mln kroków]} & \\textbf{Przebiegi z okr.} & "
             "\\textbf{Parametry sieci} & \\textbf{Wejścia} \\\\", "\\midrule"]
    for algo in ("ppo", "neat"):
        for label, d in series:
            st = [r for r in training_stats(d) if r["algo"] == algo]
            if not st:
                continue
            t = _ms([r["minutes"] for r in st])
            fl = _ms([r["first_lap"] / 1e6 for r in st])
            n_lap = sum(1 for r in st if not math.isnan(r["first_lap"]))
            pa = _ms([r["params"] for r in st])
            inp = _ms([r["inputs"] for r in st])
            lines.append(f"{NAMES[algo]} & {label} & {fmt(t)} & {fmt(fl, 2)} & {n_lap}/{len(st)} & "
                         f"{fmt(pa, 0)} & {fmt(inp, 0)} \\\\")
            summary[f"trening_{algo}_{label}"] = {"czas_min": t, "pierwsze_okr_mln": fl, "z_okr": [n_lap, len(st)],
                                                  "parametry": pa, "wejscia": inp, "przebiegi": st}
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out_dir, "tab_trening.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def failure_plot(rows, labels, reference, out_dir, plt):
    """Miejsca zakończenia nieudanych przejazdów na trasie referencyjnej: mapa toru i rozkład wzdłuż okrążenia."""
    fails = defaultdict(list)
    lap = None
    for r in rows:
        if r["scenario"] != reference or r["algo"] not in ("ppo", "neat", "human"):
            continue
        lap = f(r["lap_length_m"]) or lap
        if f(r["offtrack"]) > 0 or f(r["stuck"]) > 0 or f(r["wrong_way"]) > 0:
            fails[(r["algo"], r["series"])].append(f(r["progress_m"]) % f(r["lap_length_m"]))
    if not fails or not lap:
        return
    colors = {("ppo", labels[0]): "#2a6fdb", ("neat", labels[0]): "#e07b00"}
    if len(labels) > 1:
        colors.update({("ppo", labels[1]): "#8fb5ef", ("neat", labels[1]): "#f3b866"})
    colors[("human", labels[0])] = "#111111"
    keys = [k for k in colors if k in fails]
    names = {k: (f"{NAMES[k[0]]}, {len(fails[k])}" if k[0] == "human" else
                 f"{NAMES[k[0]]} (seria {k[1]}), {len(fails[k])}") for k in keys}

    track_img = centre = None
    try:
        from simulation.scenarios import make_env
        env = make_env(reference)
        env.reset(seed=0)
        centre = np.asarray(env.progress.centerline(2.0))[:, :2]
        sm = env.track.surface_map
        ppm = env.track.ppm
        env.close()
        from simulation.engine.track import SURFACE_CONFIG
        track_img = np.zeros(sm.shape + (3,))
        for sid, cfg in SURFACE_CONFIG.items():
            track_img[sm == sid] = np.array(cfg.color_rgb) / 255.0
    except Exception as e:  # noqa: BLE001
        print(f"[mapa toru] {e}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    if track_img is not None and centre is not None:
        ax.imshow(track_img, extent=(0, sm.shape[1] / ppm, sm.shape[0] / ppm, 0))
        rng = np.random.default_rng(0)
        s_axis = np.arange(len(centre)) * 2.0
        for k in keys:
            sv = np.asarray(fails[k])
            x = np.interp(sv, s_axis, centre[:, 0]) + rng.normal(0, 0.8, len(sv))
            y = np.interp(sv, s_axis, centre[:, 1]) + rng.normal(0, 0.8, len(sv))
            if k[0] == "human":
                ax.scatter(x, y, s=60, marker="X", color="#111111", edgecolor="white", linewidth=0.8, zorder=4)
            else:
                ax.scatter(x, y, s=10, color=colors[k], edgecolor="k", linewidth=0.2, zorder=3)
        for sv, txt in ((0.0, "start"), (100.0, "100 m"), (200.0, "200 m"), (300.0, "300 m")):
            x, y = np.interp(sv, s_axis, centre[:, 0]), np.interp(sv, s_axis, centre[:, 1])
            import matplotlib.patheffects as pe
            ax.annotate(txt, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9,
                        color="white", fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="k")])
            ax.plot(x, y, "w+", ms=7, mew=1.5)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Trasa {reference}", fontsize=11)
    ax = axes[1]
    bins = np.arange(0, lap + 10, 10)
    ax.hist([fails[k] for k in keys], bins=bins, stacked=True, color=[colors[k] for k in keys],
            label=[names[k] for k in keys])
    ax.set_xlabel("położenie wzdłuż okrążenia [m]")
    ax.set_ylabel("liczba nieudanych przejazdów")
    ax.set_title("Rozkład wzdłuż okrążenia (wszystkie μ)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "miejsca_awarii.png"), dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="+", required=True, help="ETYKIETA=katalog, np. A=experiments/v2")
    ap.add_argument("--out", default="results/raport")
    ap.add_argument("--reference", default="track_02")
    ap.add_argument("--human", default=None,
                    help="CSV z przejazdami człowieka (evaluate --algo human), dołączany do pierwszej serii")
    args = ap.parse_args()
    series = [tuple(s.split("=", 1)) for s in args.series]
    labels = [s for s, _ in series]
    os.makedirs(args.out, exist_ok=True)
    rows = load(series)
    if args.human and os.path.exists(args.human):
        with open(args.human, newline="") as fh:
            for r in csv.DictReader(fh):
                r["series"] = labels[0]
                r["algo"] = "human"
                rows.append(r)
        print(f"Dołączono przejazdy człowieka z {args.human}")
    pm = per_model(rows)
    scenarios = sorted({k[2] for k in pm}, key=lambda s: list(TRACK_TEX).index(s) if s in TRACK_TEX else 99)
    mus = sorted({k[3] for k in pm}, reverse=True)
    algos = [a for a in ("ppo", "neat", "baseline", "human") if any(k[1] == a for k in pm)]
    summary = {}

    # --- Tabela 1: trasa referencyjna, mu x1 ---
    lines = ["\\begin{tabular}{l l c c c c c}", "\\toprule",
             "\\textbf{Metoda} & \\textbf{Seria} & \\textbf{Modele} & \\textbf{Ukończone} & "
             "\\textbf{Najl. okrążenie [s]} & \\textbf{Śr. prędkość [km/h]} & \\textbf{Poślizg} \\\\", "\\midrule"]
    for algo in algos:
        shown = False
        for s in labels:
            c = agg(pm, s, algo, args.reference, 1.0, "completed")
            if c[2] == 0 or (shown and algo not in ("ppo", "neat")):
                continue
            shown = True
            bl = agg(pm, s, algo, args.reference, 1.0, "best_lap")
            sp = agg(pm, s, algo, args.reference, 1.0, "speed")
            sl = agg(pm, s, algo, args.reference, 1.0, "sliding")
            lines.append(f"{NAMES.get(algo, algo)} & {s if algo in ('ppo', 'neat') else '--'} & {c[2]} & "
                         f"{fmt(c, pct=True)} & {fmt(bl, 2)} & {fmt(sp)} & {fmt(sl, pct=True)} \\\\")
            summary[f"ref_{algo}_{s}"] = {"completed": c, "best_lap": bl, "speed": sp, "sliding": sl}
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "tab_referencyjna.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    # przejazdy człowieka są tylko na trasie referencyjnej przy mu x1 - pozostałe tablice i wykresy bez nich
    algos = [a for a in algos if a != "human"]

    # --- Tabela 2: trakcja (odsetek ukończonych) ---
    cols = [(a, s) for a in algos for s in (labels if a in ("ppo", "neat") else labels[:1])]
    head = " & ".join(f"\\textbf{{{NAMES.get(a, a)}{(' ' + s) if a in ('ppo', 'neat') else ''}}}" for a, s in cols)
    lines = ["\\begin{tabular}{l c " + "c " * len(cols) + "}", "\\toprule",
             f"\\textbf{{Trasa}} & $\\boldsymbol{{\\mu}}\\,\\times$ & {head} \\\\", "\\midrule"]
    for sc in scenarios:
        for i, mu in enumerate(mus):
            cells = []
            for a, s in cols:
                c = agg(pm, s, a, sc, mu, "completed")
                cells.append(fmt(c, pct=True))
                summary[f"trakcja_{a}_{s}_{sc}_{mu:g}"] = c
            name = TRACK_TEX.get(sc, sc) if i == 0 else ""
            lines.append(f"{name} & {str(mu).replace('.', '{,}')} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "tab_trakcja.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # --- Tabela 3: generalizacja (mu x1, trasy poza referencyjną) ---
    lines = ["\\begin{tabular}{l " + "c " * len(cols) + "}", "\\toprule",
             f"\\textbf{{Trasa}} & {head} \\\\", "\\midrule"]
    for sc in scenarios:
        if sc == args.reference:
            continue
        cells = []
        for a, s in cols:
            c = agg(pm, s, a, sc, 1.0, "completed")
            bl = agg(pm, s, a, sc, 1.0, "best_lap")
            cells.append(fmt(c, pct=True) + (f" ({fmt(bl, 1)} s)" if not math.isnan(bl[0]) else ""))
        lines.append(f"{TRACK_TEX.get(sc, sc)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "tab_generalizacja.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # --- Wykresy ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"ppo": "#2a6fdb", "neat": "#e07b00", "baseline": "#555555"}
    styles = {labels[0]: "-", **({labels[1]: "--"} if len(labels) > 1 else {})}
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for a, s in cols:
        ys = []
        for mu in mus:
            vals = [v["completed"] for (ss, aa, sc, m, _), v in pm.items()
                    if ss == s and aa == a and abs(m - mu) < 1e-9]
            # średnia po trasach i modelach
            ys.append(100 * float(np.mean(vals)) if vals else np.nan)
        ax.plot(mus, ys, marker="o", color=colors.get(a, "k"), ls=styles.get(s, "-"),
                label=f"{NAMES.get(a, a)}" + (f" (seria {s})" if a in ("ppo", "neat") else ""))
    ax.set_xlabel("mnożnik przyczepności μ ×")
    ax.set_ylabel("ukończone przejazdy [%] (średnio po trasach)")
    ax.invert_xaxis()
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "trakcja.png"), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    xt, xl = [], []
    for i, (a, s) in enumerate(cols):
        vals = [v["best_lap"] for (ss, aa, sc, m, _), v in pm.items()
                if ss == s and aa == a and sc == args.reference and abs(m - 1.0) < 1e-9]
        vals = [x for x in vals if not math.isnan(x)]
        ax.scatter([i] * len(vals), vals, color=colors.get(a, "k"), zorder=3)
        if vals:
            ax.hlines(np.mean(vals), i - 0.25, i + 0.25, color=colors.get(a, "k"))
        xt.append(i)
        xl.append(NAMES.get(a, a) + (f"\nseria {s}" if a in ("ppo", "neat") else ""))
    ax.set_xticks(xt, xl)
    ax.set_ylabel("najlepsze okrążenie [s]")
    ax.set_title(f"Trasa referencyjna ({args.reference}), μ × 1", fontsize=11)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "czasy_okrazen.png"), dpi=170)
    plt.close(fig)

    training_table(series, labels, args.out, summary)
    failure_plot(rows, labels, args.reference, args.out, plt)

    with open(os.path.join(args.out, "podsumowanie.json"), "w", encoding="utf-8") as fh:
        json.dump({k: list(v) if isinstance(v, tuple) else v for k, v in summary.items()}, fh, indent=1,
                  ensure_ascii=False, default=lambda o: list(o))
    print(f"Zapisano tabele i wykresy w {args.out}")


if __name__ == "__main__":
    main()
