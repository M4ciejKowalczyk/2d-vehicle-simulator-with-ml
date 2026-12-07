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
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from typing import List

import numpy as np

from simulation.scenarios import SCENARIOS, make_env, make_track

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


def run_episode(agent, env, seed: int | None, max_laps: int | None = None, wait_for_input: bool = False):
    """
    Jeden epizod. max_laps - zakończ po tylu okrążeniach (oszczędza czas, przydatne dla człowieka).
    wait_for_input - (tryb człowieka) symulacja rusza dopiero po pierwszym wciśnięciu gazu.
    """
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
    slip = []
    while not done:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward += reward
        slip.append(abs(env.car.v_y))
        done = terminated or truncated or (max_laps is not None and info["laps"] >= max_laps)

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
              "sim_time_s"]


def append_rows(path: str, rows: List[dict]) -> None:
    """Dopisuje wyniki epizodów do CSV (nagłówek tylko przy nowym pliku)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        if new_file:
            w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in CSV_FIELDS})


def fmt(ms, digits=1, pct=False):
    mean, std = ms
    if math.isnan(mean):
        return "-"
    if pct:
        return f"{100 * mean:.0f}%"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description="Ewaluacja agentów PPO / NEAT na tych samych trasach")
    p.add_argument("--algo", required=True, choices=["ppo", "neat", "human"])
    p.add_argument("--model", default=None, help="Model .zip (PPO) lub .pkl (NEAT); niepotrzebny dla human")
    p.add_argument("--neat-config", default=DEFAULT_NEAT_CONFIG)
    p.add_argument("--scenario", nargs="+", default=["track_02"], choices=sorted(SCENARIOS))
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
          f"akcja: {agent.action_mode}")
    header = (f"{'trasa':<15}{'mu x':>6}{'ukończone':>11}{'okrążenia':>14}{'1. okr. [s]':>16}"
              f"{'najl. okr. [s]':>16}{'wyjazdy':>9}{'postęp [m]':>18}{'śr. km/h':>15}{'poślizg':>13}"
              f"{'czas w poślizgu':>17}")
    print(header)
    print("-" * len(header))

    for scenario in args.scenario:
        for mu_scale in args.mu_scale:
            track = make_track(scenario, mu_scale=mu_scale)
            env = make_env(scenario, track=track, max_episode_steps=args.max_steps,
                           randomize_spawn=args.randomize_spawn, action_mode=agent.action_mode,
                           render_mode="human" if args.render else None)
            rows = []
            t0 = time.perf_counter()
            for ep in range(args.episodes):
                seed = args.seed + ep
                r = run_episode(agent, env, seed, max_laps=args.max_laps, wait_for_input=args.algo == "human")
                r.update(algo=args.algo, model=args.model, scenario=scenario, mu_scale=mu_scale,
                         episode=ep, seed=seed, randomize_spawn=int(args.randomize_spawn),
                         lap_length_m=round(env.progress.lap_length, 1))
                rows.append(r)
                if args.algo == "human":
                    msg = (f"okrążenia {r['laps']}, najlepsze okrążenie {r['best_lap_s']:.2f} s" if r["laps"]
                           else "bez ukończonego okrążenia")
                    print(f"Przejazd {ep + 1}/{args.episodes}: {msg}", flush=True)
            env.close()
            s = summarize(rows)
            print(f"{scenario:<15}{mu_scale:>6.2f}{fmt(s['completed'], pct=True):>11}{fmt(s['laps']):>14}"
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
