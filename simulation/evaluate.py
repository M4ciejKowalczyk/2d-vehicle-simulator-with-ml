"""
Wspólna ewaluacja agentów PPO i NEAT - te same trasy, te same miary.

Przykłady (z katalogu głównego repozytorium):
    python -m simulation.evaluate --algo neat --model models/best_neat_genome.pkl
    python -m simulation.evaluate --algo ppo  --model models/ppo_track_02/best_model.zip
    # test zmiennej trakcji: przyczepność wszystkich nawierzchni x1.0, x0.5, x0.25
    python -m simulation.evaluate --algo ppo --model models/ppo_track_02/best_model.zip --mu-scale 1 0.5 0.25
    # kilka epizodów z losowym szumem pozycji startowej, wyniki dopisywane do CSV
    python -m simulation.evaluate --algo neat --model models/best_neat_genome.pkl --episodes 5 --randomize-spawn \
        --out results/eval.csv
    # punkt odniesienia: przejazd człowieka (klawiatura/kontroler), 3 okrążenia, te same miary
    python -m simulation.evaluate --algo human --render --max-laps 3 --episodes 3 --out results/human.csv
    # trasy testowe (zero-shot) w obu kierunkach, szum obserwacji i zapis trajektorii do plot_analysis
    python -m simulation.evaluate --algo ppo --model models/ppo_train_rev/best_model.zip --scenario test \
        --include-reverse --obs-noise 0.03 --save-trajectory results/traj --out results/eval.csv

Miary (dla każdego epizodu):
    completed    - czy ukończono co najmniej jedno pełne okrążenie
    laps         - liczba ukończonych okrążeń w limicie czasu
    first_lap_s  - czas pierwszego okrążenia (start zatrzymany)
    best_lap_s   - najlepszy czas okrążenia (okrążenie lotne, jeśli było więcej niż jedno)
    offtrack     - czy epizod zakończył się wyjazdem poza tor
    progress_m   - postęp wzdłuż toru [m]
    avg_speed_kph- średnia prędkość postępu wzdłuż toru
    mean_slip    - średnia |v_y| [m/s] (miara poślizgu bocznego)
    sliding_frac - udział czasu jazdy w poślizgu (któraś oś za szczytem charakterystyki opony
                   albo siła wzdłużna przekracza mu*F_z)
    grip_usage_mean - średnie wykorzystanie przyczepności |F|/(mu*F_z) (1.0 = jazda na granicy)
    reward       - suma nagród CarEnv
  styl jazdy (do simulation.plot_analysis behavior):
    slip_p95     - 95. percentyl |v_y| [m/s]
    steer_jerk   - średnia |zmiana skrętu| między krokami (szarpanie kierownicą)
    full_throttle_pct, brake_pct - udział kroków z gazem > 0.9 / z hamowaniem > 0.1 [%]
    lidar_min_mean_m, lidar_min_p05_m - średnia i 5. percentyl najkrótszego promienia lidaru [m]
                   (margines od krawędzi toru)
    inference_us - średni czas wyznaczenia akcji przez agenta [µs]

Kolumna scenario zawiera nazwę wariantu: trasa albo trasa_rev (jazda w przeciwnym kierunku, --include-reverse).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from typing import List, Optional

import numpy as np

from simulation.scenarios import SCENARIO_CHOICES, expand_variants, make_env, make_track, variant_label

DEFAULT_NEAT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "neat_config.txt")


# ---------------------------------------------------------------------------
# Agenci (wspólny interfejs: act(obs) -> akcja)
# ---------------------------------------------------------------------------
class NeatAgent:
    def __init__(self, model_path: str, config_path: str = DEFAULT_NEAT_CONFIG):
        import pickle
        import neat
        from simulation.train_neat import genome_action_mode, load_config

        with open(model_path, "rb") as f:
            genome = pickle.load(f)
        self.action_mode = genome_action_mode(genome)
        config = load_config(config_path, self.action_mode)
        self.net = neat.nn.FeedForwardNetwork.create(genome, config)
        self.num_params = sum(1 for c in genome.connections.values() if c.enabled) + len(genome.nodes)

    def act(self, obs):
        return np.array(self.net.activate(obs), dtype=np.float32)


class PPOAgent:
    def __init__(self, model_path: str):
        from stable_baselines3 import PPO

        self.model = PPO.load(model_path, device="cpu")
        self.num_params = sum(p.numel() for p in self.model.policy.parameters())
        self.action_mode = "separate" if self.model.action_space.shape[0] == 3 else "combined"

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action


class HumanAgent:
    """Kierowca-człowiek (klawiatura/kontroler) z tym samym interfejsem co agenci. Wymaga okna Pygame."""

    num_params = 0
    action_mode = "separate"

    def __init__(self):
        from simulation.inputs.human_inputs import HumanInput

        self.inputs = HumanInput(deadzone=0.1)

    def act(self, obs):
        speed = float(obs[23]) * 40.0  # v_x z obserwacji (normalizacja CarEnv.MAX_SPEED_NORM = 40 m/s)
        return np.array(self.inputs.get_inputs(speed=speed), dtype=np.float32)


def load_agent(algo: str, model_path: str | None, neat_config: str):
    if algo == "human":
        return HumanAgent()
    if not model_path:
        raise ValueError(f"--model jest wymagany dla --algo {algo}")
    if algo == "neat":
        return NeatAgent(model_path, neat_config)
    if algo == "ppo":
        return PPOAgent(model_path)
    raise ValueError(algo)


# ---------------------------------------------------------------------------
# Ewaluacja
# ---------------------------------------------------------------------------
def _bring_window_to_front(caption: str) -> None:
    """Ustawia tytuł okna Pygame i (w Windows) wysuwa je na wierzch, żeby przechwytywało klawiaturę."""
    try:
        import pygame
        pygame.display.set_caption(caption)
        if sys.platform == "win32":
            import ctypes
            hwnd = pygame.display.get_wm_info().get("window")
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                ctypes.windll.user32.SetForegroundWindow(hwnd)
    except Exception:  # noqa: BLE001 - kosmetyka, nie może przerwać przejazdu
        pass


def _pedals(action, action_mode: str):
    """(skręt, gaz, hamulec) z akcji agenta, w zakresach [-1, 1], [0, 1], [0, 1]."""
    a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if action_mode == "combined":
        return float(a[0]), max(0.0, float(a[1])), max(0.0, -float(a[1]))
    return float(a[0]), max(0.0, float(a[1])), max(0.0, float(a[2]))


def _apply_obs_noise(obs, noise_std: float, rng: np.random.Generator):
    """Gaussowski szum obserwacji (test odporności na zakłócenia sensorów); wynik przycięty do [-1, 1]."""
    if noise_std <= 0.0:
        return obs
    noisy = obs + rng.normal(0.0, noise_std, size=obs.shape).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0)


def run_episode(agent, env, seed: int | None, max_laps: int | None = None, wait_for_input: bool = False,
                obs_noise: float = 0.0, trajectory: Optional[list] = None):
    """
    Jeden epizod. max_laps - zakończ po tylu okrążeniach (oszczędza czas, przydatne dla człowieka).
    wait_for_input - (tryb człowieka) symulacja rusza dopiero po pierwszym wciśnięciu gazu.
    obs_noise - odchylenie std szumu dodawanego do obserwacji agenta (środowisko widzi stan bez szumu).
    trajectory - lista, do której dopisywane są kolejne stany pojazdu (pozycja, prędkość, sterowanie).
    """
    rng = np.random.default_rng(seed)
    action_mode = getattr(env, "action_mode", "separate")
    max_lidar = float(getattr(env.sensor, "max_lidar_range", 40.0))
    obs, info = env.reset(seed=seed)
    if wait_for_input:
        # okno trzeba utworzyć przed pierwszym odczytem klawiatury (pygame.key wymaga zainicjowanego wideo)
        env.render()
        _bring_window_to_front("Jazda człowieka - naciśnij strzałkę w górę (lub W), aby ruszyć")
        while float(agent.act(obs)[1]) <= 0.0:
            env.render()
            if env.viewer is None:  # okno zamknięte krzyżykiem
                raise SystemExit("Okno zamknięte - przerwano przejazd.")
        _bring_window_to_front("Jazda człowieka - strzałki lub W/A/S/D")
    done = False
    total_reward = 0.0
    slip, steer_jerk, lidar_min, infer_s = [], [], [], []
    full_throttle = brake = 0
    prev_steer = None
    while not done:
        obs_in = _apply_obs_noise(obs, obs_noise, rng)
        t0 = time.perf_counter()
        action = agent.act(obs_in)
        infer_s.append(time.perf_counter() - t0)
        steer, throttle, brake_v = _pedals(action, action_mode)
        full_throttle += throttle > 0.9
        brake += brake_v > 0.1
        if prev_steer is not None:
            steer_jerk.append(abs(steer - prev_steer))
        prev_steer = steer

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        slip.append(abs(env.car.v_y))
        reading = env.last_sensor_reading
        if reading is not None:
            lidar_min.append(float(np.min(reading.lidar_distances)) * max_lidar)
        if trajectory is not None:
            trajectory.append({
                "step": info["steps"], "sim_time_s": round(info["sim_time"], 3),
                "x": round(float(env.car.x), 3), "y": round(float(env.car.y), 3),
                "heading": round(float(env.car.heading), 4), "speed_kph": round(float(info["speed_kph"]), 2),
                "v_y": round(float(env.car.v_y), 3), "steering": round(steer, 3), "throttle": round(throttle, 3),
                "brake": round(brake_v, 3), "progress_m": round(float(info["progress"]), 2),
            })
        done = terminated or truncated or (max_laps is not None and info["laps"] >= max_laps)
    n = max(1, len(infer_s))

    lap_times = info["lap_times"]
    return {
        "completed": int(info["laps"] >= 1),
        "laps": info["laps"],
        "first_lap_s": lap_times[0] if lap_times else math.nan,
        "best_lap_s": min(lap_times[1:]) if len(lap_times) > 1 else (lap_times[0] if lap_times else math.nan),
        "offtrack": int(info["offtrack"]),
        "stuck": int(info["stuck"]),
        "wrong_way": int(info.get("wrong_way", False)),
        "progress_m": info["progress"],
        "lap_fraction": info["progress"] / info["lap_length"],
        "avg_speed_kph": 3.6 * info["progress"] / max(info["sim_time"], 1e-9),
        "mean_slip": float(np.mean(slip)) if slip else 0.0,
        "sliding_frac": info["sliding_frac"],
        "grip_usage_mean": info["grip_usage_mean"],
        "reward": total_reward,
        "steps": info["steps"],
        "sim_time_s": info["sim_time"],
        "slip_p95": float(np.percentile(slip, 95)) if slip else 0.0,
        "steer_jerk": float(np.mean(steer_jerk)) if steer_jerk else 0.0,
        "full_throttle_pct": 100.0 * full_throttle / n,
        "brake_pct": 100.0 * brake / n,
        "lidar_min_mean_m": float(np.mean(lidar_min)) if lidar_min else math.nan,
        "lidar_min_p05_m": float(np.percentile(lidar_min, 5)) if lidar_min else math.nan,
        "inference_us": 1e6 * float(np.mean(infer_s)) if infer_s else 0.0,
    }


def summarize(rows: List[dict]) -> dict:
    def m(key):
        vals = np.array([r[key] for r in rows], dtype=float)
        vals = vals[~np.isnan(vals)]
        return (float(vals.mean()), float(vals.std())) if vals.size else (math.nan, math.nan)

    return {k: m(k) for k in ("completed", "laps", "first_lap_s", "best_lap_s", "offtrack",
                              "progress_m", "avg_speed_kph", "mean_slip", "sliding_frac", "grip_usage_mean",
                              "reward")}


CSV_FIELDS = ["algo", "model", "scenario", "mu_scale", "episode", "seed", "randomize_spawn", "lap_length_m",
              "completed", "laps", "first_lap_s", "best_lap_s", "offtrack", "stuck", "wrong_way", "progress_m",
              "lap_fraction", "avg_speed_kph", "mean_slip", "sliding_frac", "grip_usage_mean", "reward", "steps",
              "sim_time_s",
              # kolumny dodane na gałęzi multitrack-env (na końcu, żeby starsze skrypty czytały CSV bez zmian)
              "reverse", "obs_noise", "slip_p95", "steer_jerk", "full_throttle_pct", "brake_pct",
              "lidar_min_mean_m", "lidar_min_p05_m", "inference_us", "num_params"]


def append_rows(path: str, rows: List[dict]) -> None:
    """Dopisuje wyniki epizodów do CSV (nagłówek tylko przy nowym pliku)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    fields = CSV_FIELDS
    if not new_file:
        # Dopisywanie do pliku ze starszym nagłówkiem: zachowujemy jego kolumny (nowe miary są pomijane)
        with open(path, newline="") as f:
            fields = next(csv.reader(f), CSV_FIELDS)
        if fields != CSV_FIELDS:
            print(f"[UWAGA] {path} ma inny nagłówek niż bieżący CSV_FIELDS - zapisuję tylko jego kolumny.")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def save_trajectory_csv(path: str, trajectory: List[dict]) -> None:
    """Zapisuje trajektorię jednego przejazdu (wiersz na krok agenta)."""
    if not trajectory:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trajectory[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(trajectory)


def fmt(ms, digits=1, pct=False):
    mean, std = ms
    if math.isnan(mean):
        return "-"
    if pct:
        return f"{100 * mean:.0f}%"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _model_tag(model_path: str) -> str:
    """Krótka nazwa modelu do nazw plików trajektorii (np. 'ppo_s0' z .../ppo_s0/best_model.zip)."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    if stem in ("best_model", "final_model", "best_neat_genome"):
        return os.path.basename(os.path.dirname(os.path.abspath(model_path))) or stem
    return stem


def main():
    p = argparse.ArgumentParser(description="Ewaluacja agentów PPO / NEAT na tych samych trasach")
    p.add_argument("--algo", required=True, choices=["ppo", "neat", "human"])
    p.add_argument("--model", default=None, help="Model .zip (PPO) lub .pkl (NEAT); niepotrzebny dla human")
    p.add_argument("--neat-config", default=DEFAULT_NEAT_CONFIG)
    p.add_argument("--scenario", nargs="+", default=["track_02"], choices=SCENARIO_CHOICES,
                   help="Trasy ewaluacyjne; grupy: train, test, multitrack, all")
    p.add_argument("--include-reverse", action="store_true", help="Oceniaj także w przeciwnym kierunku tras")
    p.add_argument("--obs-noise", type=float, default=0.0,
                   help="Odchylenie std gaussowskiego szumu obserwacji agenta (test odporności sensorów)")
    p.add_argument("--save-trajectory", default=None, metavar="DIR",
                   help="Katalog na trajektorie przejazdów (CSV; wejście dla plot_analysis trajectory)")
    p.add_argument("--mu-scale", nargs="+", type=float, default=[1.0],
                   help="Mnożnik przyczepności wszystkich nawierzchni (można podać kilka)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=4000, help="Limit kroków epizodu (4000 kroków = 160 s)")
    p.add_argument("--randomize-spawn", action="store_true", help="Losowy szum pozycji startowej")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true", help="Podgląd w Pygame (wymagany dla --algo human)")
    p.add_argument("--max-laps", type=int, default=None, help="Zakończ epizod po tylu okrążeniach")
    p.add_argument("--out", default=None, help="Plik CSV, do którego dopisywane są wyniki epizodów")
    args = p.parse_args()

    if args.algo == "human":
        args.render = True
        if args.model is None:
            args.model = "human"
    agent = load_agent(args.algo, args.model, args.neat_config)
    all_rows = []
    print(f"\nAgent: {args.algo.upper()} ({args.model}), parametry sieci: {agent.num_params}, "
          f"akcja: {agent.action_mode}" + (f", szum obserwacji: {args.obs_noise}" if args.obs_noise else ""))
    header = (f"{'trasa':<24}{'mu x':>6}{'ukończone':>11}{'okrążenia':>14}{'1. okr. [s]':>16}"
              f"{'najl. okr. [s]':>16}{'wyjazdy':>9}{'postęp [m]':>18}{'śr. km/h':>15}{'poślizg':>13}"
              f"{'czas w poślizgu':>17}")
    print(header)
    print("-" * len(header))

    model_tag = _model_tag(args.model) if args.algo != "human" else "human"
    for scenario_name, rev in expand_variants(args.scenario, include_reverse=args.include_reverse):
        scenario = variant_label(scenario_name, rev)
        for mu_scale in args.mu_scale:
            track = make_track(scenario_name, mu_scale=mu_scale)
            env = make_env(scenario_name, track=track, reverse=rev, max_episode_steps=args.max_steps,
                           randomize_spawn=args.randomize_spawn, action_mode=agent.action_mode,
                           render_mode="human" if args.render else None)
            rows = []
            t0 = time.perf_counter()
            for ep in range(args.episodes):
                seed = args.seed + ep
                traj = [] if args.save_trajectory else None
                r = run_episode(agent, env, seed, max_laps=args.max_laps, wait_for_input=args.algo == "human",
                                obs_noise=args.obs_noise, trajectory=traj)
                r.update(algo=args.algo, model=args.model, scenario=scenario, mu_scale=mu_scale,
                         episode=ep, seed=seed, randomize_spawn=int(args.randomize_spawn),
                         lap_length_m=round(env.progress.lap_length, 1), reverse=int(rev),
                         obs_noise=args.obs_noise, num_params=agent.num_params)
                rows.append(r)
                if traj:
                    noise = f"_noise{args.obs_noise:g}" if args.obs_noise else ""
                    fname = f"{args.algo}_{model_tag}_{scenario}_mu{mu_scale:.2f}{noise}_ep{ep}.csv"
                    save_trajectory_csv(os.path.join(args.save_trajectory, fname), traj)
                if args.algo == "human":
                    msg = (f"okrążenia {r['laps']}, najlepsze okrążenie {r['best_lap_s']:.2f} s" if r["laps"]
                           else "bez ukończonego okrążenia")
                    print(f"Przejazd {ep + 1}/{args.episodes}: {msg}", flush=True)
            env.close()
            s = summarize(rows)
            print(f"{scenario:<24}{mu_scale:>6.2f}{fmt(s['completed'], pct=True):>11}{fmt(s['laps']):>14}"
                  f"{fmt(s['first_lap_s'], 2):>16}{fmt(s['best_lap_s'], 2):>16}{fmt(s['offtrack'], pct=True):>9}"
                  f"{fmt(s['progress_m']):>18}{fmt(s['avg_speed_kph']):>15}{fmt(s['mean_slip'], 2):>13}"
                  f"{fmt(s['sliding_frac'], pct=True):>17}"
                  f"   ({time.perf_counter() - t0:.1f} s)")
            all_rows.extend(rows)

    if args.out:
        append_rows(args.out, all_rows)
        print(f"\nWyniki epizodów dopisane do {args.out}")


if __name__ == "__main__":
    main()
