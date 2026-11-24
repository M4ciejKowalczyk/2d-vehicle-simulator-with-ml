"""
Weryfikacja modelu fizycznego pojazdu na jednorodnej, płaskiej nawierzchni (materiał do rozdziału o środowisku).

    python -m simulation.physics_check                 # tabela w konsoli
    python -m simulation.physics_check --plots results/physics   # + wykresy PNG

Manewry (dla każdej nawierzchni z SURFACE_CONFIG):
  1. Przyspieszanie z miejsca pełnym gazem: czas 0-100 km/h (jeśli osiągalne w 30 s), prędkość po 30 s.
  2. Hamowanie awaryjne ze 100 km/h (pełny hamulec, bez skrętu): droga i średnie opóźnienie.
     Odniesienie teoretyczne: s = v^2 / (2 * mu * g).
  3. Jazda po okręgu ze stopniowo rosnącą prędkością (stały skręt, gaz dozowany regulatorem):
     maksymalne przyspieszenie boczne. Odniesienie: a_y,max ~ mu * g.
  4. Skok skrętu przy 25 m/s (lub mniejszej prędkości na śliskiej nawierzchni): czy ruch pozostaje
     ograniczony (brak niestabilności numerycznej), maksymalny kąt znoszenia.
"""
from __future__ import annotations

import argparse
import math
import os

from simulation.engine.car_physics import DynamicCar, VehicleParams, magic_formula, GRAVITY
from simulation.engine.track import SURFACE_CONFIG, TerrainState


class UniformSurface:
    """Minimalny zamiennik Track: ta sama nawierzchnia wszędzie, brak nachylenia."""

    def __init__(self, mu: float, C_rr: float):
        self._state = TerrainState(mu=mu, C_rr=C_rr, grad_x=0.0, grad_y=0.0)

    def get_terrain_physics(self, x, y):
        return self._state


DT = 0.02


def accelerate(surface, params=None, t_max=30.0):
    car = DynamicCar(0.0, 0.0, 0.0, params)
    t, t100 = 0.0, math.nan
    hist = []
    while t < t_max:
        car.step(0.0, 1.0, 0.0, surface, DT)
        t += DT
        hist.append((t, car.v_x))
        if math.isnan(t100) and car.v_x >= 100 / 3.6:
            t100 = t
    return t100, car.v_x * 3.6, hist


def brake_from(surface, v0=100 / 3.6, params=None):
    car = DynamicCar(0.0, 0.0, 0.0, params)
    car.v_x = v0
    t = 0.0
    hist = []
    while car.v_x > 0.05 and t < 60.0:
        car.step(0.0, 0.0, 1.0, surface, DT)
        t += DT
        hist.append((t, car.v_x))
    dist = math.hypot(car.x, car.y)
    return dist, v0 / max(t, 1e-9), hist


def circle_ramp(surface, steer=0.15, params=None, t_max=90.0):
    """
    Stały skręt, prędkość zadana rośnie powoli (0.3 m/s na sekundę), gaz dozowany regulatorem P.
    Zwraca maksymalne przyspieszenie boczne (średnia krocząca 1 s z F_y/m) i przebieg.
    """
    car = DynamicCar(0.0, 0.0, 0.0, params)
    car.v_x = 3.0
    t = 0.0
    hist = []
    window = []
    best = 0.0
    v_ref = 3.0
    n_win = int(1.0 / DT)
    while t < t_max:
        v_ref += 0.3 * DT
        err = v_ref - car.v_x
        throttle = min(max(0.2 * err, 0.0), 1.0)
        brake = min(max(-0.2 * err, 0.0), 1.0)
        car.step(steer, throttle, brake, surface, DT)
        t += DT
        a_y = (car.F_yf * math.cos(car.current_steering) + car.F_yr) / car.p.m
        window.append(abs(a_y))
        if len(window) > n_win:
            window.pop(0)
        best = max(best, sum(window) / len(window))
        hist.append((t, car.v_x, a_y, car.sliding))
    return best, hist


def step_steer(surface, v0, params=None, t_max=4.0):
    car = DynamicCar(0.0, 0.0, 0.0, params)
    car.v_x = v0
    t = 0.0
    max_alpha = 0.0
    max_r = 0.0
    finite = True
    while t < t_max:
        car.step(1.0, 0.0, 0.0, surface, DT)
        t += DT
        vals = (car.v_x, car.v_y, car.yaw_rate, car.x, car.y)
        if not all(math.isfinite(v) for v in vals) or abs(car.yaw_rate) > 50:
            finite = False
            break
        max_alpha = max(max_alpha, abs(car.alpha_f), abs(car.alpha_r))
        max_r = max(max_r, abs(car.yaw_rate))
    return finite, math.degrees(max_alpha), max_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", default=None, help="Katalog na wykresy PNG (opcjonalnie)")
    args = ap.parse_args()

    p = VehicleParams()
    print("Parametry pojazdu:", {k: v for k, v in vars(p).items()})
    print()
    header = (f"{'nawierzchnia':<10}{'mu':>6}{'0-100 [s]':>11}{'v(30s) km/h':>13}{'hamowanie [m]':>15}"
              f"{'teoria [m]':>12}{'a_y max [g]':>13}{'skok skrętu':>15}{'max alfa':>10}")
    print(header)
    print("-" * len(header))
    results = {}
    for sid, sp in SURFACE_CONFIG.items():
        surf = UniformSurface(sp.mu, sp.C_rr)
        t100, v30, acc_h = accelerate(surf)
        dist, decel, br_h = brake_from(surf)
        theory = (100 / 3.6) ** 2 / (2 * sp.mu * GRAVITY)
        ay, circ_h = circle_ramp(surf)
        v_step = 25.0 if sp.mu >= 0.5 else 12.0
        finite, max_alpha, _ = step_steer(surf, v_step)
        results[sp.name] = dict(acc=acc_h, brake=br_h, circle=circ_h)
        print(f"{sp.name:<10}{sp.mu:>6.2f}{t100:>11.2f}{v30:>13.1f}{dist:>15.1f}{theory:>12.1f}"
              f"{ay / GRAVITY:>13.2f}{('stabilny' if finite else 'NIESTABILNY') + f' {v_step:.0f}m/s':>15}"
              f"{max_alpha:>9.1f}°")

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(args.plots, exist_ok=True)
        # Charakterystyki opony dla różnych nawierzchni (siła boczna osi przedniej przy nacisku statycznym)
        Fz_f = p.m * GRAVITY * p.l_r / (p.l_f + p.l_r)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        alphas = [i * 0.1 for i in range(0, 251)]
        for sid, sp in SURFACE_CONFIG.items():
            ys = [sp.mu * Fz_f * magic_formula(math.radians(a), p.B_f, p.C_tire, p.E_tire) / 1000 for a in alphas]
            ax.plot(alphas, ys, label=f"{sp.name} (μ={sp.mu:.2f})")
        ax.set_xlabel("kąt znoszenia α [°]")
        ax.set_ylabel("siła boczna osi przedniej [kN]")
        ax.set_title("Model Pacejki: F_y = μ·F_z·sin(C·atan(Bα − E(Bα − atan Bα)))")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.plots, "pacejka_nawierzchnie.png"), dpi=150)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for name, r in results.items():
            axes[0].plot([h[0] for h in r["acc"]], [h[1] * 3.6 for h in r["acc"]], label=name)
            axes[1].plot([h[0] for h in r["brake"]], [h[1] * 3.6 for h in r["brake"]], label=name)
        axes[0].set_title("Przyspieszanie (pełny gaz)")
        axes[1].set_title("Hamowanie ze 100 km/h (pełny hamulec)")
        for a in axes:
            a.set_xlabel("czas [s]")
            a.set_ylabel("prędkość [km/h]")
            a.grid(alpha=0.3)
            a.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.plots, "przyspieszanie_hamowanie.png"), dpi=150)
        print(f"\nWykresy zapisane w {args.plots}")


if __name__ == "__main__":
    main()
