"""
Tablica odporności na nierówności terenu (rozdział 7): odsetek ukończonych przejazdów i średni najlepszy czas
okrążenia na trasie referencyjnej w zależności od nachylenia terenu.

    python -m simulation.report_teren --parts experiments/teren --flat A=experiments/v2 B=experiments/v2_mu \
        --out results/raport_v2/tab_teren.tex

--parts: katalog z wynikami `evaluate` dla tras track_02_teren_* (pliki v2_<algo>_s<N>.csv i v2_mu_<algo>_s<N>.csv),
--flat: wyniki głównych serii (eval.csv) - z nich brana jest trasa płaska (track_02, mu x1).
Wiersz regulatora liczony jest na bieżąco (deterministyczny, jeden przejazd na trasę).
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

LEVELS = [("track_02", "Płaski"), ("track_02_teren_5", "do 6\\%"), ("track_02_teren_10", "do 12\\%"),
          ("track_02_teren_15", "do 17\\%")]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def cell(completed, laps):
    c = f"{100 * np.mean(completed):.0f}\\%"
    lap = np.nanmean(laps) if np.any(~np.isnan(laps)) else math.nan
    return c + ("" if math.isnan(lap) else f" / {lap:.1f} s".replace(".", ","))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--flat", nargs="+", required=True, help="ETYKIETA=katalog serii, np. A=experiments/v2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_model = defaultdict(lambda: defaultdict(list))  # (algo, seria, model) -> scenariusz -> wiersze
    series_dirs = dict(s.split("=", 1) for s in args.flat)
    prefix = {os.path.basename(os.path.normpath(d)): lbl for lbl, d in series_dirs.items()}
    for path in glob.glob(os.path.join(args.parts, "*.csv")):
        base = os.path.basename(path)
        lbl = next((prefix[p] for p in sorted(prefix, key=len, reverse=True) if base.startswith(p + "_")), None)
        if lbl is None:
            continue
        for r in csv.DictReader(open(path, newline="")):
            per_model[(r["algo"], lbl, r["model"])][r["scenario"]].append(r)
    for lbl, d in series_dirs.items():
        for r in csv.DictReader(open(os.path.join(d, "eval.csv"), newline="")):
            if r["scenario"] == "track_02" and f(r["mu_scale"]) == 1.0 and r["algo"] in ("ppo", "neat"):
                per_model[(r["algo"], lbl, r["model"])]["track_02"].append(r)

    lines = ["\\begin{tabular}{l l " + "c " * len(LEVELS) + "}", "\\toprule",
             "\\textbf{Metoda} & \\textbf{Seria} & " + " & ".join(f"\\textbf{{{n}}}" for _, n in LEVELS) + " \\\\",
             "\\midrule"]
    for algo, name in (("ppo", "PPO"), ("neat", "NEAT")):
        for lbl in series_dirs:
            models = [v for (a, s, _), v in per_model.items() if a == algo and s == lbl]
            cells = []
            for sc, _ in LEVELS:
                comp = [np.mean([f(r["completed"]) for r in m[sc]]) for m in models if m[sc]]
                laps = np.array([np.nanmean([f(r["best_lap_s"]) for r in m[sc]])
                                 if any(not math.isnan(f(r["best_lap_s"])) for r in m[sc]) else math.nan
                                 for m in models if m[sc]])
                cells.append(cell(comp, laps))
            lines.append(f"{name} & {lbl} & " + " & ".join(cells) + " \\\\")

    from simulation.baseline_controller import PurePursuitDriver
    from simulation.evaluate import run_episode
    from simulation.scenarios import make_env, make_track
    cells = []
    for sc, _ in LEVELS:
        env = make_env(sc, track=make_track(sc, 1.0), max_episode_steps=4000)
        r = run_episode(PurePursuitDriver(env), env, seed=0, max_laps=100)
        env.close()
        cells.append(cell([r["completed"]], np.array([r["best_lap_s"]])))
    lines.append("regulator & -- & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
