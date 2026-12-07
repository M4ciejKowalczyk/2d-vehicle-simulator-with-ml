"""
Trening i odtwarzanie agenta PPO (Stable-Baselines3) w środowisku CarEnv.

Przykłady (uruchamiać z katalogu głównego repozytorium):
    python -m simulation.train_ppo --steps 1000000                 # trening na track_02
    python -m simulation.train_ppo --steps 1000000 --render-every 0  # bez podglądu
    python -m simulation.train_ppo --play                           # odtworzenie najlepszego modelu
    tensorboard --logdir models/ppo_track_02/tb                     # wykresy (opcjonalnie)

Wynik treningu (katalog models/ppo_<scenariusz>/):
    best_model.zip   - model z najlepszą ewaluacją (postęp wzdłuż toru)
    final_model.zip  - model po ostatnim kroku
    eval_log.csv     - ewaluacje w trakcie treningu (kroki, czas, postęp, okrążenia)
    monitor/*.csv    - wszystkie epizody treningowe (nagroda, długość, postęp)
    run_info.json    - hiperparametry i czas treningu
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from simulation.scenarios import SCENARIOS, make_env

EP_INFO_KEYS = ("progress", "laps", "offtrack", "stuck")


# ---------------------------------------------------------------------------
# Środowiska
# ---------------------------------------------------------------------------
def _env_factory(scenario: str, max_steps: int, randomize_spawn: bool, monitor_dir: str | None, rank: int):
    """Zwraca funkcję tworzącą środowisko (wymagane przez SubprocVecEnv)."""

    def _init():
        from stable_baselines3.common.monitor import Monitor

        env = make_env(scenario, max_episode_steps=max_steps, randomize_spawn=randomize_spawn)
        env.reset(seed=rank)
        if monitor_dir is not None:
            env = Monitor(env, os.path.join(monitor_dir, str(rank)), info_keywords=EP_INFO_KEYS)
        return env

    return _init


def run_episode(model, env, deterministic: bool = True):
    """Jeden pełny epizod; zwraca (suma nagród, info z ostatniego kroku)."""
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    return total_reward, info


# ---------------------------------------------------------------------------
# Callbacki
# ---------------------------------------------------------------------------
def make_callbacks(args, save_dir: str):
    from stable_baselines3.common.callbacks import BaseCallback

    class EpisodeStatsCallback(BaseCallback):
        """Dopisuje do logów SB3/TensorBoard średni postęp i liczbę okrążeń z epizodów treningowych."""

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            buf = self.model.ep_info_buffer
            if buf:
                for key in ("progress", "laps", "offtrack"):
                    vals = [float(ep[key]) for ep in buf if key in ep]
                    if vals:
                        self.logger.record(f"rollout/ep_{key}_mean", float(np.mean(vals)))

    class ProgressEvalCallback(BaseCallback):
        """
        Co eval_freq kroków uruchamia deterministyczny przejazd na osobnym środowisku,
        zapisuje wynik do eval_log.csv i zachowuje najlepszy model (kryterium: postęp wzdłuż toru).
        Opcjonalnie co render_every kroków pokazuje przejazd w oknie Pygame (jak podgląd lidera w NEAT).
        """

        def __init__(self):
            super().__init__()
            self.eval_env = make_env(args.scenario, max_episode_steps=args.max_steps, randomize_spawn=False)
            self.render_env = None
            self.best_score = -np.inf
            self.last_eval = 0
            self.last_render = 0
            self.start_time = time.perf_counter()
            self.log_path = os.path.join(save_dir, "eval_log.csv")
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(["timesteps", "time_s", "reward", "progress_m", "laps",
                                        "best_lap_s", "offtrack", "steps"])

        def _evaluate(self):
            reward, info = run_episode(self.model, self.eval_env, deterministic=True)
            best_lap = min(info["lap_times"]) if info["lap_times"] else float("nan")
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow([
                    self.num_timesteps, f"{time.perf_counter() - self.start_time:.1f}", f"{reward:.2f}",
                    f"{info['progress']:.1f}", info["laps"], f"{best_lap:.2f}", int(info["offtrack"]), info["steps"]
                ])
            self.logger.record("eval/reward", reward)
            self.logger.record("eval/progress_m", info["progress"])
            self.logger.record("eval/laps", info["laps"])

            # Postęp wzdłuż toru, przy remisie (np. limit kroków) wyższa nagroda
            score = info["progress"] + 1e-3 * reward
            tag = ""
            if score > self.best_score:
                self.best_score = score
                self.model.save(os.path.join(save_dir, "best_model"))
                tag = "  --> [NOWY REKORD] zapisano best_model.zip"
            print(f"[EVAL] kroki {self.num_timesteps:>9,d} | nagroda {reward:8.1f} | postęp {info['progress']:7.1f} m"
                  f" | okrążenia {info['laps']} | najlepsze okr. {best_lap:6.2f} s"
                  f" | wyjazd {bool(info['offtrack'])}{tag}")

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last_eval >= args.eval_every:
                self.last_eval = self.num_timesteps
                self._evaluate()
            if args.render_every > 0 and self.num_timesteps - self.last_render >= args.render_every:
                self.last_render = self.num_timesteps
                if self.render_env is None:
                    self.render_env = make_env(args.scenario, max_episode_steps=args.max_steps, render_mode="human")
                print(f"  --> [PODGLĄD] kroki {self.num_timesteps:,d}")
                run_episode(self.model, self.render_env, deterministic=True)
            return True

        def _on_training_end(self) -> None:
            self._evaluate()
            if self.render_env is not None:
                self.render_env.close()

    return [EpisodeStatsCallback(), ProgressEvalCallback()]


# ---------------------------------------------------------------------------
# Trening
# ---------------------------------------------------------------------------
def train(args) -> None:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    torch.set_num_threads(1)  # sieć jest mała; wątki lepiej oddać środowiskom
    save_dir = args.save_dir or os.path.join("models", f"ppo_{args.scenario}")
    monitor_dir = os.path.join(save_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    factories = [_env_factory(args.scenario, args.max_steps, not args.no_randomize, monitor_dir, i)
                 for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(factories) if args.n_envs > 1 else DummyVecEnv(factories)
    # Obserwacje są już znormalizowane w CarEnv; normalizujemy tylko skalę nagrody (stabilniejsza funkcja wartości)
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=args.gamma)

    policy_kwargs = dict(net_arch=dict(pi=[args.hidden, args.hidden], vf=[args.hidden, args.hidden]),
                         log_std_init=args.log_std_init)
    tb_log = None
    try:
        import tensorboard  # noqa: F401
        tb_log = os.path.join(save_dir, "tb")
    except ImportError:
        pass

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tb_log,
        seed=args.seed,
        device="cpu",
        verbose=1,
    )

    run_info = {k: v for k, v in vars(args).items()}
    run_info["save_dir"] = save_dir
    print(f"Trening PPO | scenariusz: {args.scenario} | środowiska: {args.n_envs} | kroki: {args.steps:,d}")
    print(f"Długość okrążenia: {make_env(args.scenario).progress.lap_length:.1f} m")

    start = time.perf_counter()
    try:
        model.learn(total_timesteps=args.steps, callback=CallbackList(make_callbacks(args, save_dir)),
                    tb_log_name="PPO")
    except KeyboardInterrupt:
        print("\nPrzerwano trening (Ctrl+C) - zapisuję bieżący model.")
    finally:
        elapsed = time.perf_counter() - start
        model.save(os.path.join(save_dir, "final_model"))
        vec_env.save(os.path.join(save_dir, "vecnormalize.pkl"))
        run_info.update(train_time_s=round(elapsed, 1), timesteps_done=int(model.num_timesteps))
        with open(os.path.join(save_dir, "run_info.json"), "w") as f:
            json.dump(run_info, f, indent=2)
        vec_env.close()
        print(f"Zakończono: {model.num_timesteps:,d} kroków w {elapsed / 60:.1f} min. Modele w {save_dir}")


# ---------------------------------------------------------------------------
# Odtwarzanie
# ---------------------------------------------------------------------------
def play(args) -> None:
    from stable_baselines3 import PPO

    model_path = args.model or os.path.join("models", f"ppo_{args.scenario}", "best_model.zip")
    model = PPO.load(model_path, device="cpu")
    env = make_env(args.scenario, max_episode_steps=args.max_steps * 2, render_mode="human")
    print(f"Odtwarzanie {model_path} na {args.scenario} (Ctrl+C kończy)...")
    try:
        while True:
            reward, info = run_episode(model, env, deterministic=True)
            print(f"Koniec przejazdu -> Postęp: {info['progress']:.1f} m | Okrążenia: {info['laps']} | "
                  f"Czasy okrążeń: {[round(t, 2) for t in info['lap_times']]} | Nagroda: {reward:.1f} | "
                  f"Wyjazd: {info['offtrack']}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def parse_args():
    p = argparse.ArgumentParser(description="Trening i odtwarzanie PPO w symulatorze 2D")
    p.add_argument("--scenario", default="track_02", choices=sorted(SCENARIOS))
    p.add_argument("--steps", type=int, default=1_000_000, help="Liczba kroków środowiska")
    p.add_argument("--n-envs", type=int, default=min(8, os.cpu_count() or 1), help="Równoległe środowiska")
    p.add_argument("--max-steps", type=int, default=1500, help="Limit kroków epizodu (jak w NEAT)")
    p.add_argument("--no-randomize", action="store_true", help="Wyłącz losowy szum pozycji startowej")
    p.add_argument("--eval-every", type=int, default=25_000, help="Co ile kroków ewaluacja")
    p.add_argument("--render-every", type=int, default=100_000, help="Co ile kroków podgląd w Pygame (0 = wyłącz)")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    # Hiperparametry PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024, help="Kroki na środowisko w jednym rolloucie")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--hidden", type=int, default=64, help="Neurony w każdej z 2 warstw ukrytych")
    p.add_argument("--log-std-init", type=float, default=-0.5, help="Początkowy log odchylenia akcji")
    # Odtwarzanie
    p.add_argument("--play", action="store_true", help="Odtwórz zapisany model zamiast trenować")
    p.add_argument("--model", default=None, help="Ścieżka do modelu .zip (domyślnie best_model.zip)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.play:
        play(args)
    else:
        train(args)
