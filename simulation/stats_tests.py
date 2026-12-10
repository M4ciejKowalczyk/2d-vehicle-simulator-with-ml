"""
Testy statystyczne z rozdziału 7 (serie A i B oraz test terenu) liczone z zapisanych wyników ewaluacji.

    python -m simulation.stats_tests --series A=experiments/v2 B=experiments/v2_mu --teren experiments/teren

Jednostką obserwacji jest model (ziarno): najpierw uśredniane są przejazdy modelu, potem porównywane grupy.
Różnice między grupami: dwustronny test U Manna-Whitneya (scipy, metoda domyślna).
Teren: test Wilcoxona dla par (ten sam model na płaskiej trasie i przy nachyleniu do ok. 17%), podany
w trzech wariantach traktowania par bez różnicy (zsplit, Pratt i pominięcie).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

TRACKS = ["track_02", "track_02_zones", "track_01", "gen_03", "gen_04"]


def f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan


def model_key(path):
    """'.../models/ppo_s3/best_model.zip' -> 'ppo_s3' (działa dla ścieżek z Windows i Linuksa)."""
    parts = path.replace("\\", "/").split("/")
    return next((p for p in reversed(parts) if p.startswith(("ppo_s", "neat_s"))), path)


def load_eval(path):
    """(algo, scenariusz, mu, model) -> lista wierszy."""
    out = defaultdict(list)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["algo"] in ("ppo", "neat"):
                out[(r["algo"], r["scenario"], round(f(r["mu_scale"]), 3), model_key(r["model"]))].append(r)
    return out


def per_model(data, algo, scenario, mu, col):
    vals = {}
    for (a, sc, m, key), rows in data.items():
        if a == algo and sc == scenario and abs(m - mu) < 1e-9:
            xs = [f(r[col]) for r in rows]
            xs = [x for x in xs if not math.isnan(x)]
            vals[key] = float(np.mean(xs)) if xs else math.nan
    return vals


def track_mean(data, algo, mu):
    """Odsetek ukończonych przejazdów modelu uśredniony po pięciu trasach ewaluacyjnych."""
    per = defaultdict(list)
    for sc in TRACKS:
        for key, v in per_model(data, algo, sc, mu, "completed").items():
            per[key].append(v)
    return {k: float(np.mean(v)) for k, v in per.items()}


def mw(a, b):
    a = [x for x in a if not math.isnan(x)]
    b = [x for x in b if not math.isnan(x)]
    if len(a) < 2 or len(b) < 2:
        return math.nan
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def train_minutes(series_dir):
    out = {"ppo": [], "neat": []}
    for d in sorted(glob.glob(os.path.join(series_dir, "models", "*_s*"))):
        name = os.path.basename(d)
        if name.startswith("ppo") and os.path.exists(os.path.join(d, "run_info.json")):
            info = json.load(open(os.path.join(d, "run_info.json")))
            out["ppo"].append(f(info.get("train_time_s")) / 60)
        elif name.startswith("neat") and os.path.exists(os.path.join(d, "neat_log.csv")):
            rows = list(csv.DictReader(open(os.path.join(d, "neat_log.csv"), newline="")))
            if rows:
                out["neat"].append(f(rows[-1]["cum_time_s"]) / 60)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs=2, required=True, help="A=katalog_serii_A B=katalog_serii_B")
    ap.add_argument("--teren", default=None, help="katalog z wynikami tras track_02_teren_* (opcjonalnie)")
    args = ap.parse_args()
    (la, da), (lb, db) = (s.split("=", 1) for s in args.series)
    A, B = load_eval(os.path.join(da, "eval.csv")), load_eval(os.path.join(db, "eval.csv"))
    res = []

    def add(opis, p):
        res.append((opis, p))

    v = lambda d: list(d.values())  # noqa: E731
    add(f"seria {la}: ukończone okrążenia PPO vs NEAT (track_02, mu x1)",
        mw(v(per_model(A, "ppo", "track_02", 1.0, "completed")), v(per_model(A, "neat", "track_02", 1.0, "completed"))))
    add(f"seria {la}: najlepsze okrążenie PPO vs NEAT",
        mw(v(per_model(A, "ppo", "track_02", 1.0, "best_lap_s")), v(per_model(A, "neat", "track_02", 1.0, "best_lap_s"))))
    add(f"PPO: najlepsze okrążenie seria {la} vs {lb}",
        mw(v(per_model(A, "ppo", "track_02", 1.0, "best_lap_s")), v(per_model(B, "ppo", "track_02", 1.0, "best_lap_s"))))
    add(f"NEAT: najlepsze okrążenie seria {la} vs {lb}",
        mw(v(per_model(A, "neat", "track_02", 1.0, "best_lap_s")), v(per_model(B, "neat", "track_02", 1.0, "best_lap_s"))))
    add(f"seria {lb}: najlepsze okrążenie PPO vs NEAT",
        mw(v(per_model(B, "ppo", "track_02", 1.0, "best_lap_s")), v(per_model(B, "neat", "track_02", 1.0, "best_lap_s"))))
    a75 = v(per_model(A, "ppo", "track_02", 0.75, "completed")) + v(per_model(A, "neat", "track_02", 0.75, "completed"))
    b75 = v(per_model(B, "ppo", "track_02", 0.75, "completed")) + v(per_model(B, "neat", "track_02", 0.75, "completed"))
    add(f"mu x0.75, track_02: ukończone {la} vs {lb} (obie metody łącznie)", mw(a75, b75))
    for algo in ("ppo", "neat"):
        for mu in (1.0, 0.75, 0.5):
            add(f"{algo.upper()}, mu x{mu}: ukończone średnio po trasach {la} vs {lb}",
                mw(v(track_mean(A, algo, mu)), v(track_mean(B, algo, mu))))
    for lbl, d in ((la, da), (lb, db)):
        t = train_minutes(d)
        if t["ppo"] and t["neat"]:
            add(f"seria {lbl}: czas treningu PPO vs NEAT", mw(t["ppo"], t["neat"]))

    if args.teren:
        flat, steep = {}, {}
        for lbl, data, prefix in ((la, A, os.path.basename(os.path.normpath(da))),
                                  (lb, B, os.path.basename(os.path.normpath(db)))):
            for algo in ("ppo", "neat"):
                for key, val in per_model(data, algo, "track_02", 1.0, "completed").items():
                    flat[f"{prefix}_{key}"] = val
        for path in glob.glob(os.path.join(args.teren, "*.csv")):
            rows = [r for r in csv.DictReader(open(path, newline="")) if r["scenario"] == "track_02_teren_15"]
            if rows:
                steep[os.path.splitext(os.path.basename(path))[0]] = float(np.mean([f(r["completed"]) for r in rows]))
        keys = sorted(set(flat) & set(steep))
        x = np.array([flat[k] for k in keys])
        y = np.array([steep[k] for k in keys])
        print(f"Teren: {len(keys)} modeli, ukończone płasko {100 * x.mean():.0f}%, "
              f"przy nachyleniu do ok. 17% {100 * y.mean():.0f}%, par bez zmiany: {int(np.sum(x == y))}")
        add("teren: Wilcoxon dla par, różnice zerowe dzielone (zsplit)",
            float(wilcoxon(x, y, zero_method="zsplit").pvalue))
        add("teren: Wilcoxon dla par, metoda Pratta",
            float(wilcoxon(x, y, zero_method="pratt").pvalue))
        add("teren: Wilcoxon dla par, pary bez różnicy pominięte",
            float(wilcoxon(x, y, zero_method="wilcox").pvalue))

    width = max(len(o) for o, _ in res)
    for opis, p in res:
        print(f"{opis:<{width}}  p = {p:.3f}")


if __name__ == "__main__":
    main()
