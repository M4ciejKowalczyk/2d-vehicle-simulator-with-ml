"""
Wrapper Gymnasium przełączający środowisko między wieloma trasami (i kierunkami jazdy)
przy każdym wywołaniu reset().

Każdy wariant (trasa, reverse) ma własne CarEnv (z własną mapą postępu); obiekt Track jest współdzielony
przez oba kierunki tej samej trasy. Metody sterujące treningiem (np. set_mu_scale_range dla curriculum
przyczepności) są przekazywane do wszystkich wewnętrznych środowisk.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import gymnasium as gym
import numpy as np

from simulation.scenarios import make_env, make_track, variant_label


class MultiTrackEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        variants: Sequence[Tuple[str, bool]],
        mu_scale: float = 1.0,
        sampling: str = "random",
        **env_kwargs,
    ):
        """
        :param variants: Lista par (nazwa_scenariusza, reverse).
        :param mu_scale: Globalny mnożnik przyczepności.
        :param sampling: 'random' (losowanie trasy przy reset) lub 'round_robin' (kolejno).
        :param env_kwargs: Argumenty przekazywane do każdego wewnętrznego CarEnv.
        """
        super().__init__()
        if not variants:
            raise ValueError("Lista wariantów nie może być pusta.")
        if sampling not in ("random", "round_robin"):
            raise ValueError(f"Nieznany tryb sampling: {sampling}")

        self.variants = list(variants)
        self.sampling = sampling

        # Współdzielenie obiektu Track dla wariantów forward/reverse tej samej mapy
        track_cache = {}
        self.envs = []
        for sc_name, reverse in self.variants:
            if sc_name not in track_cache:
                track_cache[sc_name] = make_track(sc_name, mu_scale=mu_scale)
            env = make_env(sc_name, track=track_cache[sc_name], reverse=reverse, **env_kwargs)
            self.envs.append(env)

        self.action_space = self.envs[0].action_space
        self.observation_space = self.envs[0].observation_space
        self.render_mode = env_kwargs.get("render_mode")

        self._active_idx = 0
        self._rr_cursor = 0

    @property
    def active_env(self):
        return self.envs[self._active_idx]

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if self.sampling == "random":
            self._active_idx = int(self.np_random.integers(0, len(self.envs)))
        else:
            self._active_idx = self._rr_cursor % len(self.envs)
            self._rr_cursor += 1

        sub_seed = int(self.np_random.integers(0, 2**31 - 1))
        obs, info = self.active_env.reset(seed=sub_seed, options=options)
        sc_name, reverse = self.variants[self._active_idx]
        info["scenario"] = sc_name
        info["reverse"] = reverse
        info["variant"] = variant_label(sc_name, reverse)
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.active_env.step(action)
        sc_name, reverse = self.variants[self._active_idx]
        info["scenario"] = sc_name
        info["reverse"] = reverse
        info["variant"] = variant_label(sc_name, reverse)
        return obs, reward, terminated, truncated, info

    def set_mu_scale_range(self, mu_scale_range):
        """Przekazuje przedział losowania przyczepności (curriculum) do wszystkich tras."""
        for env in self.envs:
            env.set_mu_scale_range(mu_scale_range)

    # Atrybuty aktywnego środowiska używane przez skrypty (podgląd, ewaluacja)
    @property
    def car(self):
        return self.active_env.car

    @property
    def sensor(self):
        return self.active_env.sensor

    @property
    def last_sensor_reading(self):
        return self.active_env.last_sensor_reading

    @property
    def action_mode(self):
        return self.active_env.action_mode

    def render(self):
        return self.active_env.render()

    def close(self):
        for env in self.envs:
            env.close()