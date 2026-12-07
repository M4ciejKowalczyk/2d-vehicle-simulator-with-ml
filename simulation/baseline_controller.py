"""
Klasyczny (nieuczący się) regulator referencyjny: śledzenie linii środkowej metodą pure pursuit
oraz dobór prędkości z promienia zakrętów przed pojazdem (v = sqrt(k * mu * g * R)).

Do czego służy:
  * sprawdzenie, że trasa jest przejezdna przy danej fizyce i przyczepności (test modelu i tras),
  * dodatkowy punkt odniesienia w porównaniu z PPO i NEAT (sterownik "z wiedzą o trasie",
    ale bez optymalizacji toru jazdy).

    python -m simulation.baseline_controller --scenario track_02
    python -m simulation.baseline_controller --scenario track_02_zones --render
    python -m simulation.baseline_controller --scenario track_02 --mu-scale 0.5 --out results/baseline.csv

Uwaga: regulator korzysta z wiedzy niedostępnej dla agentów (linia środkowa z mapy postępu i lokalne mu
pod pojazdem i przed nim), więc nie jest "uczciwym" konkurentem - to punkt odniesienia.
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from simulation.scenarios import SCENARIOS, make_env, make_track
from simulation.track_generator import centerline_from_progress


class PurePursuitDriver:
    num_params = 0
    action_mode = "separate"

    def __init__(self, env, lookahead_m: float = 6.0, lookahead_per_speed: float = 0.15, grip_margin: float = 0.6,
                 brake_horizon_m: float = 60.0):
        """
        :param lookahead_m, lookahead_per_speed: odległość punktu docelowego = lookahead_m + k * v [m]
        :param grip_margin: ułamek przyczepności wykorzystywany w zakrętach (v = sqrt(k * mu * g * R))
        Wartości domyślne dobrane siatką parametrów tak, by przejechać track_02, track_01, gen_01 i gen_03.
        """
        self.env = env
        self.lookahead = lookahead_m
        self.lookahead_per_speed = lookahead_per_speed
        self.k = grip_margin
        self.horizon = brake_horizon_m
        self.pts = centerline_from_progress(env.progress, step_m=1.0)
        n = len(self.pts)
        self.step = env.progress.lap_length / n
        # promień krzywizny linii środkowej w każdym punkcie (okrąg przez punkty i-w, i, i+w)
        w = max(2, int(6.0 / self.step))
        a, b, c = np.roll(self.pts, w, 0), self.pts, np.roll(self.pts, -w, 0)
        ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
        cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        self.radius = np.clip(ab * bc * ca / np.maximum(2.0 * cross, 1e-9), 1.0, 1e4)

    def _nearest(self, x, y):
        d = (self.pts[:, 0] - x) ** 2 + (self.pts[:, 1] - y) ** 2
        return int(np.argmin(d))

    def act(self, obs):
        car = self.env.car
        track = self.env.track
        n = len(self.pts)
        i = self._nearest(car.x, car.y)

        # --- skręt: pure pursuit do punktu oddalonego o lookahead (rośnie z prędkością) ---
        ld = self.lookahead + self.lookahead_per_speed * max(car.v_x, 0.0)
        j = (i + int(ld / self.step)) % n
        tx, ty = self.pts[j]
        dx, dy = tx - car.x, ty - car.y
        local_y = -dx * math.sin(car.heading) + dy * math.cos(car.heading)
        dist2 = dx * dx + dy * dy
        curvature = 2.0 * local_y / max(dist2, 1e-6)
        delta = math.atan(car.wheelbase * curvature)
        steer = float(np.clip(delta / car.max_steer, -1.0, 1.0))

        # --- prędkość: najmniejsza dopuszczalna w horyzoncie z uwzględnieniem drogi hamowania ---
        mu_here = max(car.mu, 0.05)
        v_target = 60.0
        decel = 0.7 * mu_here * 9.81
        for s_ahead in range(0, int(self.horizon), 2):
            k = (i + int(s_ahead / self.step)) % n
            px, py = self.pts[k]
            mu_k = max(track.get_terrain_physics(px, py).mu, 0.05)
            v_corner = math.sqrt(self.k * mu_k * 9.81 * self.radius[k])
            # z prędkości v można wyhamować do v_corner na drodze s_ahead: v^2 = v_corner^2 + 2 a s
            v_target = min(v_target, math.sqrt(v_corner ** 2 + 2.0 * decel * s_ahead))
        err = v_target - car.v_x
        throttle = float(np.clip(0.5 * err, 0.0, 1.0))
        # gaz ograniczany przy dużym skręcie i przy uślizgu tyłu (napęd na tylną oś): część przyczepności
        # tylnej osi musi zostać na siłę boczną, inaczej pełny gaz w zakręcie obraca pojazd
        throttle *= max(0.25, 1.0 - 0.7 * abs(steer))
        if abs(car.v_y) > 1.5:
            throttle = min(throttle, 0.2)
        brake = float(np.clip(-0.4 * err, 0.0, 1.0))
        return np.array([steer, throttle, brake], dtype=np.float32)


def main():
    from simulation.evaluate import append_rows, run_episode

    p = argparse.ArgumentParser(description="Regulator referencyjny pure pursuit")
    p.add_argument("--scenario", nargs="+", default=["track_02"], choices=sorted(SCENARIOS))
    p.add_argument("--mu-scale", nargs="+", type=float, default=[1.0])
    p.add_argument("--max-laps", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--out", default=None, help="CSV (format jak simulation.evaluate, algo=baseline)")
    args = p.parse_args()

    rows = []
    for sc in args.scenario:
        for mu in args.mu_scale:
            env = make_env(sc, track=make_track(sc, mu_scale=mu), max_episode_steps=args.max_steps,
                           render_mode="human" if args.render else None)
            driver = PurePursuitDriver(env)
            r = run_episode(driver, env, seed=0, max_laps=args.max_laps)
            r.update(algo="baseline", model="pure_pursuit", scenario=sc, mu_scale=mu, episode=0, seed=0,
                     randomize_spawn=0, lap_length_m=round(env.progress.lap_length, 1))
            rows.append(r)
            laps = ", ".join(f"{t:.2f}" for t in env.lap_times) or "-"
            print(f"{sc:<15} mu x{mu:<5g} okrążenia {r['laps']} | czasy [s]: {laps} | wyjazd {bool(r['offtrack'])} | "
                  f"śr. {r['avg_speed_kph']:.1f} km/h | poślizg {100 * r['sliding_frac']:.0f}%")
            env.close()
    if args.out:
        append_rows(args.out, rows)


if __name__ == "__main__":
    main()
