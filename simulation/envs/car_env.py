import dataclasses
import math
import os
import warnings
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from simulation.engine.car_physics import DynamicCar, VehicleParams
from simulation.engine.track import Track, MU_NORM
from simulation.engine.sensors import Sensor
from simulation.engine.progress import TrackProgress

class CarEnv(gym.Env):
    metadata = {'render_modes': ['human'], "render_fps": 25}  # decyzja agenta co 2 x 0,02 s

    # Stałe normalizacyjne dla stanu wewnętrznego pojazdu
    MAX_SPEED_NORM = 40.0  # m/s (ok. 144 km/h)
    MAX_YAW_RATE_NORM = 5.0  # rad/s
    MAX_SLOPE_NORM = 0.5  # Maksymalne nachylenie wzdłużne (m/m)
    WRONG_WAY_M = 30.0  # cofnięcie się o tyle metrów względem najlepszego postępu = jazda pod prąd (koniec epizodu)
    # Przyczepność normalizowana stałą MU_NORM z track.py (suchy asfalt = 1.0)

    # Kolejność składowych akcji: [skręt, gaz, hamulec]
    ACTION_STEER, ACTION_THROTTLE, ACTION_BRAKE = 0, 1, 2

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
        vehicle_params: VehicleParams | None = None,
        action_mode: str = "separate",
        random_start: bool = False,
        random_start_max_speed: float = 12.0,
        random_start_standing_prob: float = 0.3,
        mu_scale_range: Tuple[float, float] | None = None,
        slide_penalty: float = 0.0,
        offtrack_penalty: float = 100.0,
        stop_penalty: float = 100.0,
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
        :param vehicle_params: Parametry pojazdu (masa, opony, napęd...); None = wartości domyślne.
        :param action_mode: "separate" - akcja [skręt, gaz, hamulec] (3 wyjścia sieci),
                            "combined" - akcja [skręt, gaz/hamulec] (2 wyjścia; wartość ujemna drugiej
                            składowej = hamowanie).
        :param random_start: (trening) start w losowym miejscu linii środkowej toru, z losowym przesunięciem
                             bocznym, kursem wzdłuż toru i prędkością początkową z [0, random_start_max_speed] m/s.
                             Agent częściej trafia na różne zakręty z różną prędkością. Pomiar czasu okrążeń
                             ma sens tylko przy starcie z linii startu (random_start=False, ewaluacja).
                             Odsetek random_start_standing_prob startów odbywa się z postoju.
        :param slide_penalty: kara za każdy krok jazdy w poślizgu (któraś oś za szczytem charakterystyki opony);
                              domyślnie 0 (wyłączona).
        :param offtrack_penalty: kara za wyjazd poza tor (koniec epizodu); ~ równowartość tylu metrów postępu
        :param stop_penalty: kara za utknięcie albo jazdę pod prąd (koniec epizodu)
        :param mu_scale_range: (trening) (min, max) - w każdym epizodzie przyczepność wszystkich nawierzchni
                               mnożona przez losową wartość z tego przedziału (randomizacja warunków).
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
        self.vehicle_params = vehicle_params
        self.random_start = random_start
        self.random_start_max_speed = random_start_max_speed
        self.random_start_standing_prob = random_start_standing_prob
        self.mu_scale_range = mu_scale_range
        self.slide_penalty = slide_penalty
        self.offtrack_penalty = offtrack_penalty
        self.stop_penalty = stop_penalty
        self._base_surface_config = dict(track.surface_config)
        self.mu_scale = 1.0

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

        # --- PRZESTRZEŃ AKCJI (każda składowa w [-1.0, 1.0]) ---
        # "separate": [skręt, gaz, hamulec]
        #     skręt:   -1 = maks. w lewo, +1 = maks. w prawo
        #     gaz:     max(0, a) -> stopień wciśnięcia pedału [0, 1] (wartości ujemne = pedał puszczony)
        #     hamulec: max(0, a) -> stopień wciśnięcia pedału [0, 1]
        # "combined": [skręt, a], gdzie a > 0 -> gaz = a, a < 0 -> hamulec = -a (jedna oś pedałów)
        # Symetryczny przedział [-1, 1] pasuje do wyjść tanh (NEAT) i zaleceń SB3/Gymnasium dla PPO.
        if action_mode not in ("separate", "combined"):
            raise ValueError(f"Nieznany action_mode: {action_mode}")
        self.action_mode = action_mode
        self.action_dim = 3 if action_mode == "separate" else 2
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_dim,),
            dtype=np.float32
        )

        self.ego_obs_size = 6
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
        self.prev_action = np.zeros(3, dtype=np.float32)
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

        if self.mu_scale_range is not None:
            lo, hi = self.mu_scale_range
            self.mu_scale = float(self.np_random.uniform(lo, hi))
            self.track.surface_config = {k: dataclasses.replace(v, mu=v.mu * self.mu_scale)
                                         for k, v in self._base_surface_config.items()}
            self.sensor._mu_lookup = None  # sondy tarcia muszą odczytać nowe wartości

        x, y, heading = self.base_spawn
        v0 = 0.0
        if self.random_start and self.progress is not None:
            x, y, heading, v0 = self._sample_track_start()

        if self.randomize_spawn:
            x += float(self.np_random.uniform(-0.5, 0.5))
            y += float(self.np_random.uniform(-0.5, 0.5))
            heading += float(self.np_random.uniform(-0.08, 0.08))

        self.car = DynamicCar(x=x, y=y, heading=heading, params=self.vehicle_params)
        self.car.v_x = v0
        self.current_step = 0
        self.low_speed_timer = 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.total_distance = 0.0
        self._reset_progress_state()

        obs = self._get_observation()
        info = self._get_info(offtrack=False)

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action_mode='{self.action_mode}' wymaga akcji o {self.action_dim} składowych, "
                f"otrzymano kształt {action.shape}. Model mógł być trenowany w innym trybie akcji "
                "albo pochodzi z wersji sprzed zmiany fizyki (wtedy trzeba go wytrenować ponownie)."
            )
        action = np.clip(action, -1.0, 1.0)
        steering = float(action[0])
        if self.action_mode == "separate":
            throttle = max(0.0, float(action[self.ACTION_THROTTLE]))
            brake = max(0.0, float(action[self.ACTION_BRAKE]))
        else:
            throttle = max(0.0, float(action[1]))
            brake = max(0.0, -float(action[1]))

        self.current_step += 1
        step_distance = 0.0
        offtrack = False
        sliding_frames = 0

        for _ in range(self.frame_skip):
            self.car.step(steering, throttle, brake, self.track, dt=self.dt)
            self.grip_usage_sum += self.car.grip_usage
            self.physics_frames += 1
            if self.car.sliding:
                self.sliding_time += self.dt
                sliding_frames += 1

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

        # Jazda pod prąd: cofnięcie się o więcej niż WRONG_WAY_M względem najlepszego postępu kończy epizod
        self.best_track_progress = max(self.best_track_progress, self.track_progress)
        wrong_way = self.progress is not None and (
            self.track_progress < self.best_track_progress - self.WRONG_WAY_M)

        # --- OBLICZANIE NAGRODY (REWARD SHAPING) ---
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

        # 2b. Kara za jazdę w poślizgu (któraś oś za szczytem charakterystyki opony) - sygnał "przesadziłeś
        #     z prędkością lub skrętem" pojawia się zanim pojazd wypadnie z toru
        reward -= self.slide_penalty * sliding_frames / self.frame_skip

        # 3. Kara za gwałtowne szarpanie kierownicą (promuje płynność sterowania)
        steer_jerk = abs(steering - float(self.prev_action[self.ACTION_STEER]))
        reward -= steer_jerk * 0.05

        # 4. Mała stała kara czasowa (motywuje do szybszej jazdy zamiast toczenia się)
        reward -= 0.05 * effective_dt

        # Warunki końca epizodu
        terminated = False
        if offtrack:
            reward -= self.offtrack_penalty  # Kara za wypadnięcie z trasy
            terminated = True
        elif stuck or wrong_way:
            reward -= self.stop_penalty  # Kara za zatrzymanie się / utknięcie albo jazdę pod prąd
            terminated = True

        truncated = self.current_step >= self.max_episode_steps

        # Zapamiętujemy akcję w postaci fizycznej [skręt, gaz, hamulec] (telemetria, kara za szarpanie)
        self.prev_action = np.array([steering, throttle, brake], dtype=np.float32)
        obs = self._get_observation()
        info = self._get_info(offtrack=offtrack, stuck=stuck, wrong_way=wrong_way)

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info



    def set_mu_scale_range(self, mu_scale_range):
        """Zmienia przedział losowania mnożnika przyczepności (od następnego reset); None = bez zmian mu."""
        self.mu_scale_range = tuple(mu_scale_range) if mu_scale_range is not None else None
        if self.mu_scale_range is None:
            self.track.surface_config = dict(self._base_surface_config)
            self.sensor._mu_lookup = None
            self.mu_scale = 1.0

    def _sample_track_start(self):
        """Losowy punkt startowy na linii środkowej (przesunięcie boczne, kurs wzdłuż toru, prędkość)."""
        pts = self.progress.centerline(2.0)
        n = len(pts)
        for _ in range(20):
            i = int(self.np_random.integers(n))
            a, b = pts[(i - 2) % n], pts[(i + 2) % n]
            heading = math.atan2(b[1] - a[1], b[0] - a[0])
            lateral = float(self.np_random.uniform(-2.0, 2.0))
            x = pts[i][0] - math.sin(heading) * lateral
            y = pts[i][1] + math.cos(heading) * lateral
            heading += float(self.np_random.uniform(-0.1, 0.1))
            probe = DynamicCar(x=x, y=y, heading=heading)
            if not self.track.is_offtrack(probe.get_corners(), self.offtrack_surface_ids, 1):
                # część startów z postoju - polityka musi umieć ruszyć z miejsca (tak startuje ewaluacja)
                if self.np_random.uniform() < self.random_start_standing_prob:
                    return x, y, heading, 0.0
                return x, y, heading, float(self.np_random.uniform(0.0, self.random_start_max_speed))
        x, y, heading = self.base_spawn
        return x, y, heading, 0.0

    def _reset_progress_state(self):
        self.sim_time = 0.0
        self.sliding_time = 0.0  # czas jazdy w poślizgu (któraś oś za szczytem charakterystyki opony)
        self.grip_usage_sum = 0.0
        self.physics_frames = 0
        self.track_progress = 0.0  # skumulowany postęp wzdłuż toru [m] (netto, cofanie odejmuje)
        self.best_track_progress = 0.0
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

        # 2. Cechy wewnętrzne auta i podłoża pod kołami (6 cech)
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
            np.clip(terrain.mu / MU_NORM, 0.0, 1.0),
            np.clip(longitudinal_slope / self.MAX_SLOPE_NORM, -1.0, 1.0),
            # rzeczywisty kąt skrętu kół (przy ograniczonej prędkości skrętu jest częścią stanu)
            np.clip(self.car.current_steering / self.car.max_steer, -1.0, 1.0),
        ], dtype=np.float32)

        obs = np.concatenate([sensor_obs, ego_obs]).astype(np.float32)

        return np.clip(obs, -1.0, 1.0)

    def _get_info(self, offtrack: bool = False, stuck: bool = False, wrong_way: bool = False) -> dict[str, Any]:
        """Zwraca słownik diagnostyczny (przydatny do logowania w TensorBoard oraz dla funkcji fitness w NEAT)."""
        return {
            "distance": self.total_distance,
            "speed_kph": math.hypot(self.car.v_x, self.car.v_y) * 3.6,
            "v_x": self.car.v_x,
            "v_y": self.car.v_y,
            "offtrack": offtrack,
            "stuck": stuck,
            "wrong_way": wrong_way,
            "steps": self.current_step,
            "sim_time": self.sim_time,
            "progress": self.track_progress,
            "laps": self.laps,
            "lap_times": list(self.lap_times),
            "lap_length": self.progress.lap_length if self.progress is not None else float("nan"),
            "sliding_time": self.sliding_time,
            "sliding_frac": self.sliding_time / self.sim_time if self.sim_time > 0 else 0.0,
            "grip_usage_mean": self.grip_usage_sum / self.physics_frames if self.physics_frames else 0.0,
            "mu": self.car.mu,
            "mu_scale": self.mu_scale,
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
            "Slip F (deg)": f"{math.degrees(self.car.alpha_f):>6.1f}",
            "Slip R (deg)": f"{math.degrees(self.car.alpha_r):>6.1f}",
            "Grip used": f"{self.car.grip_usage:>6.2f}",
            "Surface mu": f"{self.car.mu:>6.2f}",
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

        self.viewer.draw_input_telemetry(
            float(self.prev_action[self.ACTION_STEER]),
            max(0.0, float(self.prev_action[self.ACTION_THROTTLE])),
            max(0.0, float(self.prev_action[self.ACTION_BRAKE])),
        )

        pygame.display.flip()
        target_fps = int(1.0 / (self.dt * self.frame_skip))
        self.viewer.clock.tick(target_fps)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None