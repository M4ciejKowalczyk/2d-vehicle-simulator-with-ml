"""
Trening i odtwarzanie agenta PPO (Stable-Baselines3) w środowisku CarEnv.

Przykłady (uruchamiać z katalogu głównego repozytorium):
    python -m simulation.train_ppo --steps 1000000                 # trening na track_02
    python -m simulation.train_ppo --steps 1000000 --render-every 0  # bez podglądu
    python -m simulation.train_ppo --scenario track_02 gen_01 gen_02 # trening na kilku trasach
    python -m simulation.train_ppo --scenario train --include-reverse  # trasy treningowe w obu kierunkach
    python -m simulation.train_ppo --play                           # odtworzenie najlepszego modelu
    python -m simulation.train_ppo --max-time 18 --render-every 0    # limit czasu treningu: 18 min
    tensorboard --logdir models/ppo_track_02/tb                     # wykresy (opcjonalnie)

Limit czasu (--max-time, minuty) liczony jest od początku uczenia (bez tworzenia środowisk i modelu);
trening kończy się po pierwszym kroku, w którym limit został przekroczony. Gdy podano tylko --max-time,
limit kroków (--steps) nie obowiązuje. Curriculum przyczepności liczy wtedy postęp względem czasu.

Przy kilku trasach (lub --include-reverse) każde środowisko równoległe to MultiTrackEnv, które losuje
trasę i kierunek jazdy przy każdym resecie (--track-sampling episode, domyślnie). --track-sampling worker
przywraca wcześniejszy podział: środowisko i ma na stałe trasę i % liczba_tras.

Wynik treningu (katalog models/ppo_<scenariusze>/):
    best_model.zip   - model z najlepszą ewaluacją (postęp wzdłuż toru, średnio na trasach treningowych)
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

from simulation.scenarios import (SCENARIO_CHOICES, curriculum_mu_range, expand_variants, make_env,
                                  make_training_env, variant_label)

EP_INFO_KEYS = ("progress", "laps", "offtrack", "stuck", "wrong_way", "sliding_frac")


# ---------------------------------------------------------------------------
# Środowiska
# ---------------------------------------------------------------------------
DEFAULT_ACTION_MODE = "separate"


def _env_factory(variants, max_steps: int, randomize_spawn: bool, monitor_dir: str | None, rank: int,
                 action_mode: str = DEFAULT_ACTION_MODE, random_start: bool = False, mu_scale_range=None):
    """
    Zwraca funkcję tworzącą środowisko (wymagane przez SubprocVecEnv).
    :param variants: lista wariantów [(trasa, reverse)]; jeden -> CarEnv, kilka -> MultiTrackEnv
    """

    def _init():
        from stable_baselines3.common.monitor import Monitor

        env = make_training_env(variants, max_episode_steps=max_steps, randomize_spawn=randomize_spawn,
                                action_mode=action_mode, random_start=random_start, mu_scale_range=mu_scale_range)
        env.reset(seed=rank)
        if monitor_dir is not None:
            keys = EP_INFO_KEYS + (("variant",) if len(variants) > 1 else ())
            env = Monitor(env, os.path.join(monitor_dir, str(rank)), info_keywords=keys)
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
def training_progress(args, num_timesteps: int, elapsed_s: float) -> float:
    """Postęp treningu w [0, 1]: względem limitu czasu, jeśli jest ustawiony, inaczej względem kroków."""
    if args.max_time:
        return min(1.0, elapsed_s / (60.0 * args.max_time))
    return num_timesteps / args.steps


def make_callbacks(args, variants, save_dir: str):
    from stable_baselines3.common.callbacks import BaseCallback

    class TimeLimitCallback(BaseCallback):
        """Kończy uczenie po przekroczeniu limitu czasu --max-time (sprawdzane po każdym kroku)."""

        def _on_training_start(self) -> None:
            self.t0 = time.perf_counter()

        def _on_step(self) -> bool:
            if time.perf_counter() - self.t0 >= 60.0 * args.max_time:
                print(f"[LIMIT CZASU] {args.max_time} min - koniec treningu po {self.num_timesteps:,d} krokach")
                return False
            return True

    class EpisodeStatsCallback(BaseCallback):
        """Dopisuje do logów SB3/TensorBoard średni postęp i liczbę okrążeń z epizodów treningowych."""

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            buf = self.model.ep_info_buffer
            if buf:
                for key in ("progress", "laps", "offtrack", "sliding_frac"):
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
            # Ewaluacja na każdym wariancie treningowym (trasa, kierunek), deterministyczny start
            self.eval_envs = [make_env(sc, reverse=rev, max_episode_steps=args.max_steps, randomize_spawn=False,
                                       action_mode=args.action_mode)
                              for sc, rev in variants]
            self.render_env = None
            self.best_score = -np.inf
            self.last_eval = 0
            self.last_render = 0
            self.start_time = time.perf_counter()
            self.log_path = os.path.join(save_dir, "eval_log.csv")
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(["timesteps", "time_s", "reward", "progress_m", "laps",
                                        "best_lap_s", "offtrack", "steps", "lap_frac", "sliding_frac"])

        def _evaluate(self):
            runs = [run_episode(self.model, env, deterministic=True) for env in self.eval_envs]
            rewards = [r for r, _ in runs]
            infos = [i for _, i in runs]
            reward = float(np.mean(rewards))
            progress = float(np.mean([i["progress"] for i in infos]))
            lap_frac = float(np.mean([i["progress"] / i["lap_length"] for i in infos]))
            laps = min(i["laps"] for i in infos)
            sliding = float(np.mean([i["sliding_frac"] for i in infos]))
            first = infos[0]
            best_lap = min(first["lap_times"]) if first["lap_times"] else float("nan")
            offtrack = int(any(i["offtrack"] for i in infos))
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow([
                    self.num_timesteps, f"{time.perf_counter() - self.start_time:.1f}", f"{reward:.2f}",
                    f"{progress:.1f}", laps, f"{best_lap:.2f}", offtrack, first["steps"],
                    f"{lap_frac:.4f}", f"{sliding:.4f}"
                ])
            self.logger.record("eval/reward", reward)
            self.logger.record("eval/progress_m", progress)
            self.logger.record("eval/lap_frac", lap_frac)
            self.logger.record("eval/laps", laps)

            # Postęp wzdłuż toru (ułamek okrążenia, średnio na trasach); przy remisie wyższa nagroda
            score = lap_frac + 1e-4 * reward
            tag = ""
            if score > self.best_score:
                self.best_score = score
                self.model.save(os.path.join(save_dir, "best_model"))
                tag = "  --> [NOWY REKORD] zapisano best_model.zip"
            print(f"[EVAL] kroki {self.num_timesteps:>9,d} | nagroda {reward:8.1f} | postęp {progress:7.1f} m"
                  f" ({lap_frac:.2f} okr.) | okrążenia {laps} | najlepsze okr. {best_lap:6.2f} s"
                  f" | poślizg {100 * sliding:3.0f}% | wyjazd {bool(offtrack)}{tag}")

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last_eval >= args.eval_every:
                self.last_eval = self.num_timesteps
                self._evaluate()
            if args.render_every > 0 and self.num_timesteps - self.last_render >= args.render_every:
                self.last_render = self.num_timesteps
                if self.render_env is None:
                    sc, rev = variants[0]
                    self.render_env = make_env(sc, reverse=rev, max_episode_steps=args.max_steps,
                                               render_mode="human", action_mode=args.action_mode)
                print(f"  --> [PODGLĄD] kroki {self.num_timesteps:,d}")
                run_episode(self.model, self.render_env, deterministic=True)
            return True

        def _on_training_end(self) -> None:
            self._evaluate()
            if self.render_env is not None:
                self.render_env.close()

    class MuCurriculumCallback(BaseCallback):
        """Curriculum przyczepności: co 2048 kroków aktualizuje przedział mnożnika mu w środowiskach."""

        def __init__(self):
            super().__init__()
            self.last = -10 ** 9
            self.t0 = time.perf_counter()

        def _update(self):
            final = tuple(args.mu_scale_range) if args.mu_scale_range else (1.0, 1.0)
            progress = training_progress(args, self.num_timesteps, time.perf_counter() - self.t0)
            rng = curriculum_mu_range(progress, args.mu_curriculum, final, args.curriculum_frac)
            self.training_env.env_method("set_mu_scale_range", rng)
            self.logger.record("train/mu_scale_lo", rng[0])
            self.logger.record("train/mu_scale_hi", rng[1])

        def _on_training_start(self) -> None:
            self.t0 = time.perf_counter()
            self._update()

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= 2048:
                self.last = self.num_timesteps
                self._update()
            return True

    callbacks = [EpisodeStatsCallback(), ProgressEvalCallback()]
    if args.max_time:
        callbacks.append(TimeLimitCallback())
    if args.mu_curriculum is not None:
        callbacks.append(MuCurriculumCallback())
    return callbacks


# ---------------------------------------------------------------------------
# Trening
# ---------------------------------------------------------------------------
def train(args) -> None:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    torch.set_num_threads(1)  # sieć jest mała; wątki lepiej oddać środowiskom
    variants = expand_variants(args.scenario, include_reverse=args.include_reverse)
    save_dir = args.save_dir or os.path.join("models", "ppo_" + run_tag(args))
    monitor_dir = os.path.join(save_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    # Przy kilku wariantach: każde środowisko losuje trasę w każdym epizodzie (episode)
    # albo środowiska równoległe dostają warianty po kolei, na stałe (worker)
    if args.track_sampling == "worker":
        env_variants = [[variants[i % len(variants)]] for i in range(args.n_envs)]
    else:
        env_variants = [variants] * args.n_envs
    factories = [_env_factory(env_variants[i], args.max_steps, not args.no_randomize,
                              monitor_dir, i, args.action_mode, not args.no_random_start,
                              tuple(args.mu_scale_range) if args.mu_scale_range else None)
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
        use_sde=args.use_sde,
        sde_sample_freq=args.sde_sample_freq,
        tensorboard_log=tb_log,
        seed=args.seed,
        device="cpu",
        verbose=1,
    )

    # Osobny (mniejszy) początkowy szum dla skrętu: przy dużej prędkości nawet kilka stopni skrętu kół
    # zmienia przyspieszenie boczne o ~1 g, więc szum eksploracji na skręcie powodowałby ciągłe poślizgi
    if args.log_std_init_steer is not None and not args.use_sde:
        with torch.no_grad():
            model.policy.log_std[0] = args.log_std_init_steer

    run_info = {k: v for k, v in vars(args).items()}
    run_info["save_dir"] = save_dir
    run_info["variants"] = [variant_label(sc, rev) for sc, rev in variants]
    budget = f"kroki: {args.steps:,d}" if args.steps else "kroki: bez limitu"
    if args.max_time:
        budget += f" | limit czasu: {args.max_time} min"
    print(f"Trening PPO | warianty ({len(variants)}): {', '.join(run_info['variants'])} | "
          f"akcja: {args.action_mode} | środowiska: {args.n_envs} ({args.track_sampling}) | {budget}"
          f" | ziarno: {args.seed}")
    for sc, rev in variants:
        print(f"  {variant_label(sc, rev)}: długość okrążenia {make_env(sc, reverse=rev).progress.lap_length:.1f} m")

    start = time.perf_counter()
    try:
        model.learn(total_timesteps=args.steps or 10 ** 12, callback=CallbackList(make_callbacks(args, variants, save_dir)),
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

    model_path = args.model or os.path.join("models", "ppo_" + run_tag(args), "best_model.zip")
    model = PPO.load(model_path, device="cpu")
    mode = "separate" if model.action_space.shape[0] == 3 else "combined"
    sc = expand_variants(args.scenario)[0][0]
    env = make_env(sc, reverse=args.reverse, max_episode_steps=args.max_steps * 2, render_mode="human",
                   action_mode=mode)
    print(f"Odtwarzanie {model_path} na {variant_label(sc, args.reverse)} (Ctrl+C kończy)...")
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


def run_tag(args) -> str:
    """Nazwa katalogu wyników z listy tras (np. 'track_02', 'train_rev')."""
    return "+".join(args.scenario) + ("_rev" if args.include_reverse else "")


def parse_args():
    p = argparse.ArgumentParser(description="Trening i odtwarzanie PPO w symulatorze 2D")
    p.add_argument("--scenario", nargs="+", default=["track_02"], choices=SCENARIO_CHOICES,
                   help="Trasa (lub kilka tras) treningowych; grupy: train, test, multitrack, all")
    p.add_argument("--include-reverse", action="store_true",
                   help="Trenuj także w przeciwnym kierunku każdej trasy")
    p.add_argument("--track-sampling", default="episode", choices=["episode", "worker"],
                   help="Przy kilku trasach: episode = losowanie trasy w każdym epizodzie (MultiTrackEnv), "
                        "worker = stała trasa dla każdego środowiska równoległego")
    p.add_argument("--steps", type=int, default=None,
                   help="Liczba kroków środowiska (domyślnie 1 mln; przy samym --max-time bez limitu kroków)")
    p.add_argument("--max-time", type=float, default=None, metavar="MIN",
                   help="Limit czasu uczenia w minutach (porównanie metod przy równym czasie obliczeń)")
    p.add_argument("--n-envs", type=int, default=min(8, os.cpu_count() or 1), help="Równoległe środowiska")
    p.add_argument("--max-steps", type=int, default=1500, help="Limit kroków epizodu (jak w NEAT)")
    p.add_argument("--action-mode", default=DEFAULT_ACTION_MODE, choices=["separate", "combined"],
                   help="separate = [skręt, gaz, hamulec], combined = [skręt, gaz/hamulec]")
    p.add_argument("--no-randomize", action="store_true", help="Wyłącz losowy szum pozycji startowej")
    p.add_argument("--no-random-start", action="store_true",
                   help="Start zawsze z linii startu (domyślnie trening startuje w losowym miejscu trasy)")
    p.add_argument("--mu-scale-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                   help="Losowy mnożnik przyczepności w każdym epizodzie treningowym, np. 0.4 1.0")
    p.add_argument("--mu-curriculum", type=float, default=None, metavar="START",
                   help="Curriculum: trening zaczyna się przy mnożniku mu = START (np. 2.0) i schodzi liniowo do "
                        "docelowego (1.0 albo --mu-scale-range) w pierwszej części budżetu (--curriculum-frac)")
    p.add_argument("--curriculum-frac", type=float, default=0.5, help="Ułamek budżetu na curriculum")
    p.add_argument("--eval-every", type=int, default=25_000, help="Co ile kroków ewaluacja")
    p.add_argument("--render-every", type=int, default=100_000, help="Co ile kroków podgląd w Pygame (0 = wyłącz)")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    # Hiperparametry PPO
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=1024, help="Kroki na środowisko w jednym rolloucie")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.995,
                   help="Współczynnik dyskontowania (0.995 -> horyzont ~8 s; przy 0.99 wypadnięcie z toru "
                        "było dla agenta prawie bezkosztowe w porównaniu z szybką jazdą)")
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01,
                   help="Bonus entropii (podtrzymuje eksplorację, m.in. hamowania przed zakrętami)")
    p.add_argument("--hidden", type=int, default=64, help="Neurony w każdej z 2 warstw ukrytych")
    p.add_argument("--log-std-init-steer", type=float, default=-2.0,
                   help="Początkowy log odchylenia dla skrętu (domyślnie -2.0 -> std 0.14); None = jak pozostałe")
    p.add_argument("--use-sde", action="store_true",
                   help="gSDE: szum eksploracji zależny od stanu i skorelowany w czasie (zamiast niezależnego co krok)")
    p.add_argument("--sde-sample-freq", type=int, default=4, help="Co ile kroków losować nową macierz szumu gSDE")
    p.add_argument("--log-std-init", type=float, default=-1.0,
                   help="Początkowy log odchylenia akcji (-1.0 -> std 0.37; przy -0.5 szum skrętu powodował ciągłe poślizgi)")
    # Odtwarzanie
    p.add_argument("--play", action="store_true", help="Odtwórz zapisany model zamiast trenować")
    p.add_argument("--model", default=None, help="Ścieżka do modelu .zip (domyślnie best_model.zip)")
    p.add_argument("--reverse", action="store_true", help="Odtwarzaj w przeciwnym kierunku trasy (--play)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.steps is None and not args.max_time:
        args.steps = 1_000_000
    if args.play:
        play(args)
    else:
        train(args)
