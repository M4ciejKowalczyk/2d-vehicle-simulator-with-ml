import math
import os
import warnings
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from simulation.engine.car_physics import DynamicCar
from simulation.engine.track import Track
from simulation.engine.sensors import Sensor
from simulation.engine.progress import TrackProgress

class CarEnv(gym.Env):
    metadata = {'render_modes': ['human'], "render_fps": 50}

    # Stałe normalizacyjne dla stanu wewnętrznego pojazdu
    MAX_SPEED_NORM = 30.0  # m/s (ok. 108 km/h)
    MAX_YAW_RATE_NORM = 5.0  # rad/s
    MAX_MU_NORM = 15.0  # Maksymalne tarcie z SURFACE_CONFIG (Asfalt)
    MAX_SLOPE_NORM = 0.5  # Maksymalne nachylenie wzdłużne (m/m)

    def __init__(
        self,
        track: Track,
        spawn_point: Tuple[float, float, float] = (15.0, 30.0, 1.57),
        sensor: Sensor | None = None,
        dt: float = 0.02,
        frame_skip: int = 2,
        max_episode_steps: int = 1500,
        offtrack_surface_ids: Tuple[int, ...] = (1,),
        min_wheels_off: int = 2,
        render_mode: str | None = None,
        randomize_spawn: bool = False,
        reward_mode: str = "progress",
    ):
        """
        :param track: Ziniacjalizowany obiekt klasy Track (współdzielony między środowiskami).
        :param spawn_point: Krotka (x, y, heading_rad) określająca pozycję startową.
        :param sensor: Opcjonalna instancja Sensor (jeśli None, tworzy domyślną).
        :param dt: Krok czasowy pojedynczej iteracji fizyki (w sekundach).
        :param frame_skip: Liczba kroków fizyki na jedną decyzję agenta.
        :param max_episode_steps: Limit kroków agenta przed ucięciem epizodu (truncated).
        :param offtrack_surface_ids: ID nawierzchni traktowanych jako wyjazd poza tor (1 = Trawa).
        :param min_wheels_off: Ile kół musi znaleźć się poza torem, by zakończyć epizod.
        :param render_mode: "human" dla podglądu w Pygame lub None dla szybkiego treningu.
        :param randomize_spawn: Czy dodawać drobny szum do pozycji/kąta na starcie (zapobiega overfittingowi).
        :param reward_mode: "progress" - nagroda za postęp wzdłuż toru (odległość geodezyjna od linii startu),
                            "distance" - nagroda za drogę przebytą wzdłuż osi auta (wersja pierwotna).
        """
        self.track = track
        self.base_spawn = spawn_point
        self.sensor = sensor if sensor is not None else Sensor(offtrack_surface_ids=offtrack_surface_ids)
        self.dt = dt
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.offtrack_surface_ids = offtrack_surface_ids
        self.min_wheels_off = min_wheels_off
        self.render_mode = render_mode
        self.randomize_spawn = randomize_spawn

        # Mapa postępu wzdłuż toru (okrążenia, czas okrążenia, nagroda za postęp).
        # Linia startu przechodzi przez spawn_point prostopadle do kierunku startowego.
        try:
            self.progress = TrackProgress.for_track(track, spawn_point, offtrack_surface_ids)
        except ValueError as e:
            self.progress = None
            if reward_mode == "progress":
                warnings.warn(f"Brak mapy postępu ({e}). Używam reward_mode='distance'.")
                reward_mode = "distance"
        if reward_mode not in ("progress", "distance"):
            raise ValueError(f"Nieznany reward_mode: {reward_mode}")
        self.reward_mode = reward_mode

        # --- PRZESTRZEŃ AKCJI: [throttle, steering] w zakresie [-1.0, 1.0] ---
        # TODO rozdzielić throttle i brake
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        self.ego_obs_size = 5
        total_obs_size = self.sensor.observation_size + self.ego_obs_size

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(total_obs_size,),
            dtype=np.float32
        )

        # Stan epizodu
        self.car: Optional[DynamicCar] = None
        self.last_sensor_reading = None
        self.current_step = 0
        self.low_speed_timer = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.total_distance = 0.0
        self._reset_progress_state()

        # Leniwa inicjalizacja wizualizacji (tylko gdy potrzebna)
        self.viewer = None
        self.track_surface = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:

        super().reset(seed=seed)

        x, y, heading = self.base_spawn

        if self.randomize_spawn:
            x += float(self.np_random.uniform(-0.5, 0.5))
            y += float(self.np_random.uniform(-0.5, 0.5))
            heading += float(self.np_random.uniform(-0.08, 0.08))

        self.car = DynamicCar(x=x, y=y, heading=heading)
        self.current_step = 0
        self.low_speed_timer = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.total_distance = 0.0
        self._reset_progress_state()

        obs = self._get_observation()
        info = self._get_info(offtrack=False)

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(action, -1.0, 1.0)
        throttle = float(action[0])
        steering = float(action[1])

        self.current_step += 1
        step_distance = 0.0
        offtrack = False

        for _ in range(self.frame_skip):
            self.car.step(throttle, steering, self.track, dt=self.dt)

            # Dystans pokonany do przodu w tym pod-kroku
            if self.car.v_x > 0:
                step_distance += self.car.v_x * self.dt

            # Sprawdzenie wyjazdu poza tor
            corners = self.car.get_corners()
            if self.track.is_offtrack(corners, self.offtrack_surface_ids, self.min_wheels_off):
                offtrack = True
                self.car.crashed = True
                break

        self.total_distance += step_distance
        self.sim_time += self.dt * self.frame_skip
        progress_delta = self._update_progress()

        # Aktualizacja licznika bezruchu (Anti-Stuck)
        total_speed = math.hypot(self.car.v_x, self.car.v_y)
        effective_dt = self.dt * self.frame_skip
        if total_speed < 1.0:
            self.low_speed_timer += effective_dt
        else:
            self.low_speed_timer = 0.0

        stuck = self.low_speed_timer >= 3.0  # 3 sekundy poniżej 1 m/s kończą epizod

        # --- OBLICZANIE NAGRODY (REWARD SHAPING) ---
        # TODO opracować lepszą funkcję nagrody
        reward = 0.0

        # 1. Główna nagroda za postęp (w metrach)
        if self.reward_mode == "progress":
            # postęp wzdłuż toru: jazda w kółko lub pod prąd nie jest nagradzana
            reward += progress_delta * 1.0
        else:
            # droga wzdłuż osi auta (wersja pierwotna)
            reward += step_distance * 1.0

        # 2. Lekka kara za nadmierny uślizg boczny (promuje kontrolowaną jazdę)
        slip_penalty = abs(self.car.v_y) * 0.02 * effective_dt
        reward -= slip_penalty

        # 3. Kara za gwałtowne szarpanie kierownicą (promuje płynność sterowania)
        steer_jerk = abs(steering - float(self.prev_action[1]))
        reward -= steer_jerk * 0.05

        # 4. Mała stała kara czasowa (motywuje do szybszej jazdy zamiast toczenia się)
        reward -= 0.05 * effective_dt

        # Warunki końca epizodu
        terminated = False
        if offtrack:
            reward -= 10.0  # Kara za wypadnięcie z trasy
            terminated = True
        elif stuck:
            reward -= 5.0  # Kara za zatrzymanie się / utknięcie
            terminated = True

        truncated = self.current_step >= self.max_episode_steps

        self.prev_action = action.copy()
        obs = self._get_observation()
        info = self._get_info(offtrack=offtrack, stuck=stuck)

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info



    def _reset_progress_state(self):
        self.sim_time = 0.0
        self.track_progress = 0.0  # skumulowany postęp wzdłuż toru [m] (netto, cofanie odejmuje)
        self.laps = 0
        self.lap_times = []
        self._lap_start_time = 0.0
        self._last_track_pos = float("nan")
        if self.progress is not None and self.car is not None:
            self._last_track_pos = self.progress.at(self.car.x, self.car.y)

    def _update_progress(self) -> float:
        """Aktualizuje postęp wzdłuż toru i licznik okrążeń. Zwraca przyrost postępu [m]."""
        if self.progress is None:
            return 0.0
        pos = self.progress.at(self.car.x, self.car.y)
        if not math.isfinite(pos):
            return 0.0  # poza mapą postępu (np. trawa) - brak przyrostu
        if not math.isfinite(self._last_track_pos):
            self._last_track_pos = pos
            return 0.0
        delta = self.progress.wrap_delta(pos, self._last_track_pos)
        self._last_track_pos = pos
        self.track_progress += delta

        # Okrążenie zaliczone, gdy postęp netto przekroczy kolejną wielokrotność długości okrążenia
        while self.track_progress >= (self.laps + 1) * self.progress.lap_length:
            self.laps += 1
            self.lap_times.append(self.sim_time - self._lap_start_time)
            self._lap_start_time = self.sim_time
        return delta

    def _get_observation(self) -> np.ndarray:
        # 1. Skan z czujników zewnętrznych (23 cechy)
        self.last_sensor_reading = self.sensor.scan(
            self.car.x, self.car.y, self.car.heading, self.track
        )
        sensor_obs = self.last_sensor_reading.to_observation_vector()

        # 2. Cechy wewnętrzne auta i podłoża pod kołami (5 cech)
        terrain = self.track.get_terrain_physics(self.car.x, self.car.y)

        # Nachylenie terenu rzutowane na oś wzdłużną samochodu (+ pod górę, - z górki)
        longitudinal_slope = (
                terrain.grad_x * math.cos(self.car.heading)
                + terrain.grad_y * math.sin(self.car.heading)
        )

        ego_obs = np.array([
            np.clip(self.car.v_x / self.MAX_SPEED_NORM, -1.0, 1.0),
            np.clip(self.car.v_y / self.MAX_SPEED_NORM, -1.0, 1.0),
            np.clip(self.car.yaw_rate / self.MAX_YAW_RATE_NORM, -1.0, 1.0),
            np.clip(terrain.mu / self.MAX_MU_NORM, 0.0, 1.0),
            np.clip(longitudinal_slope / self.MAX_SLOPE_NORM, -1.0, 1.0)
        ], dtype=np.float32)

        obs = np.concatenate([sensor_obs, ego_obs]).astype(np.float32)

        return np.clip(obs, -1.0, 1.0)

    def _get_info(self, offtrack: bool = False, stuck: bool = False) -> dict[str, Any]:
        """Zwraca słownik diagnostyczny (przydatny do logowania w TensorBoard oraz dla funkcji fitness w NEAT)."""
        return {
            "distance": self.total_distance,
            "speed_kph": math.hypot(self.car.v_x, self.car.v_y) * 3.6,
            "v_x": self.car.v_x,
            "v_y": self.car.v_y,
            "offtrack": offtrack,
            "stuck": stuck,
            "steps": self.current_step,
            "sim_time": self.sim_time,
            "progress": self.track_progress,
            "laps": self.laps,
            "lap_times": list(self.lap_times),
            "lap_length": self.progress.lap_length if self.progress is not None else float("nan"),
        }

    def render(self):
        if self.render_mode != "human":
            return

            # Leniwa inicjalizacja PygameViewer tylko wtedy, gdy faktycznie renderujemy
        if self.viewer is None:
            # Bez tego SDL przechwytuje Ctrl+C i nie da się przerwać odtwarzania z terminala
            os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")
            import pygame
            from simulation.render.pygame_viewer import PygameViewer
            self.viewer = PygameViewer(pixels_per_meter=self.track.ppm)
            self.track_surface = self.viewer.generate_track_surface(self.track)

        import pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        speed_kph = math.hypot(self.car.v_x, self.car.v_y) * 3.6
        telemetry_data = {
            "Step": f"{self.current_step:>6d}",
            "Dist (m)": f"{self.total_distance:>6.1f}",
            "Speed (km/h)": f"{speed_kph:>6.1f}",
            "V_x (m/s)": f"{self.car.v_x:>6.2f}",
            "V_y (m/s)": f"{self.car.v_y:>6.2f}",
            "Steer (deg)": f"{math.degrees(self.car.current_steering):>6.1f}",
            "Progress (m)": f"{self.track_progress:>6.1f}",
            "Laps": f"{self.laps:>6d}",
        }

        self.viewer.render(
            self.car.x, self.car.y, self.car.heading,
            self.car.length, self.car.width,
            self.track_surface, self.car.current_steering,
            offtrack=self.car.crashed,
            telemetry=telemetry_data
        )

        if self.last_sensor_reading is not None:
            self.viewer.draw_sensors(self.car.x, self.car.y, self.last_sensor_reading)

        self.viewer.draw_input_telemetry(float(self.prev_action[0]), float(self.prev_action[1]))

        pygame.display.flip()
        target_fps = int(1.0 / (self.dt * self.frame_skip))
        self.viewer.clock.tick(target_fps)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None