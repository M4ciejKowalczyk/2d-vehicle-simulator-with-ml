from dataclasses import dataclass
import numpy as np

from simulation.engine.track import MU_NORM

@dataclass
class SensorReading:
    # Dane dla sieci neuronowej (znormalizowane)
    lidar_distances: np.ndarray  # Kształt: (num_rays,), zakres [0.0, 1.0]
    probe_mu: np.ndarray  # Kształt: (num_probes,), zakres [0.0, 1.0]
    probe_slope: np.ndarray  # Kształt: (num_probes,), zakres [-1.0, 1.0]

    # Dane geometryczne dla PygameViewer (w metrach, układ globalny)
    ray_endpoints: np.ndarray  # Kształt: (num_rays, 2) -> (x, y) końca każdego promienia
    ray_hits: np.ndarray  # Kształt: (num_rays,) -> bool, czy promień trafił w granicę
    probe_coords: np.ndarray  # Kształt: (num_probes, 2) -> (x, y) każdej sondy
    probe_raw_mu: np.ndarray  # Kształt: (num_probes,) -> surowe mu do kolorowania sond



    def to_observation_vector(self) -> np.ndarray:
        """Łączy wszystkie odczyty czujników w płaski wektor 1D (float32)."""
        return np.concatenate([
            self.lidar_distances,
            self.probe_mu,
            self.probe_slope
        ]).astype(np.float32)


class Sensor:
    def __init__(
        self,
        ray_angles_deg=(-90, -60, -40, -25, -10, 0, 10, 25, 40, 60, 90),
        max_lidar_range=40.0,
        lidar_resolution=0.1,
        probe_angles_deg=(-20, 0, 20),
        probe_distances=(6.0, 15.0),
        offtrack_surface_ids=(1,),  # Domyślnie 1 = Grass (Trawa) stanowi granicę toru
        max_mu=MU_NORM,  # Do normalizacji współczynnika tarcia (suchy asfalt = 1.0)
        max_slope=0.5  # Maksymalne spodziewane nachylenie (m/m) do normalizacji
    ):
        self.ray_angles_rel = np.radians(np.array(ray_angles_deg, dtype=np.float32))
        self.num_rays = len(self.ray_angles_rel)
        self.max_lidar_range = float(max_lidar_range)
        self.offtrack_surface_ids = np.array(offtrack_surface_ids, dtype=np.int8)

        num_steps = int(self.max_lidar_range / lidar_resolution) + 1
        self.step_distances = np.linspace(0.0, self.max_lidar_range, num_steps, dtype=np.float32)

        probe_angles_rad = np.radians(np.array(probe_angles_deg, dtype=np.float32))
        probe_dists = np.array(probe_distances, dtype=np.float32)

        # Siatka kombinacji (kąt x odległość) spłaszczona do 1D
        angles_grid, dists_grid = np.meshgrid(probe_angles_rad, probe_dists, indexing='ij')
        self.probe_angles_rel = angles_grid.ravel()
        self.probe_dists = dists_grid.ravel()
        self.num_probes = len(self.probe_dists)

        # Parametry normalizacji
        self.max_mu = float(max_mu)
        self.max_slope = float(max_slope)

        # Tabela szybkiego mapowania: surface_id -> mu (inicjalizowana przy pierwszym skanie)
        self._mu_lookup = None

    @property
    def observation_size(self) -> int:
        """Całkowita liczba cech zwracanych przez sensor"""
        return self.num_rays + (2 * self.num_probes)

    def _init_mu_lookup(self, track):
        max_id = max(track.surface_config.keys())
        self._mu_lookup = np.zeros(max_id + 1, dtype=np.float32)
        for surf_id, surf_physics in track.surface_config.items():
            self._mu_lookup[surf_id] = surf_physics.mu

    def scan(self, car_x: float, car_y: float, car_heading: float, track) -> SensorReading:
        if self._mu_lookup is None:
            self._init_mu_lookup(track)

        # WYKRYWANIE KRAWĘDZI

        # Globalne kąty promieni: kształt (num_rays, 1)
        # Uwzględnienie pozycji pozjadu i dodanie wymiaru do ułatwienia dalszych obliczeń
        global_ray_angles = (car_heading + self.ray_angles_rel)[:, np.newaxis]
        cos_rays = np.cos(global_ray_angles)
        sin_rays = np.sin(global_ray_angles)

        # Macierze współrzędnych (num_rays, num_steps) w metrach
        steps_row = self.step_distances[np.newaxis, :]
        ray_x = car_x + cos_rays * steps_row
        ray_y = car_y + sin_rays * steps_row

        # Przeliczenie na piksele
        px = (ray_x * track.ppm).astype(np.int32)
        py = (ray_y * track.ppm).astype(np.int32)

        # Wyjście poza obszar obrazu również traktujemy jako kolizję z granicą
        out_of_bounds = (px < 0) | (px >= track.width) | (py < 0) | (py >= track.height)
        px_clipped = np.clip(px, 0, track.width - 1)
        py_clipped = np.clip(py, 0, track.height - 1)

        # Odczyt ID nawierzchni dla wszystkich punktów wszystkich promieni naraz
        sampled_surfaces = track.surface_map[py_clipped, px_clipped]
        is_offtrack = np.isin(sampled_surfaces, self.offtrack_surface_ids) | out_of_bounds

        # Ignorujemy punkt zerowy (pod środkiem auta), by uniknąć artefaktów zaokrągleń
        is_offtrack[:, 0] = False

        # Sprawdzenie, które promienie w ogóle w coś trafiły
        ray_hits = np.any(is_offtrack, axis=1)
        first_hit_indices = np.argmax(is_offtrack, axis=1)

        # Wyznaczenie dystansu w metrach oraz normalizacja do [0.0, 1.0]
        hit_distances = np.where(
            ray_hits,
            self.step_distances[first_hit_indices],
            self.max_lidar_range
        )
        normalized_lidar = hit_distances / self.max_lidar_range

        # Współrzędne końców promieni do wizualizacji (num_rays, 2)
        end_x = car_x + np.cos(car_heading + self.ray_angles_rel) * hit_distances
        end_y = car_y + np.sin(car_heading + self.ray_angles_rel) * hit_distances
        ray_endpoints = np.column_stack((end_x, end_y))

        # WYKRYWANIE ZMIAN TERENU MU + WYSOKOŚĆ

        global_probe_angles = car_heading + self.probe_angles_rel
        probe_x = car_x + np.cos(global_probe_angles) * self.probe_dists
        probe_y = car_y + np.sin(global_probe_angles) * self.probe_dists
        probe_coords = np.column_stack((probe_x, probe_y))

        p_px = np.clip((probe_x * track.ppm).astype(np.int32), 0, track.width - 1)
        p_py = np.clip((probe_y * track.ppm).astype(np.int32), 0, track.height - 1)

        # Szybki odczyt tarcia (mu) w punktach sond
        probe_surf_ids = track.surface_map[p_py, p_px]
        probe_raw_mu = self._mu_lookup[probe_surf_ids]
        normalized_mu = np.clip(probe_raw_mu / self.max_mu, 0.0, 1.0)

        # Odczyt wysokości pod autem oraz w punktach sond
        car_px = int(np.clip(car_x * track.ppm, 0, track.width - 1))
        car_py = int(np.clip(car_y * track.ppm, 0, track.height - 1))
        car_height = track.height_map[car_py, car_px]

        probe_heights = track.height_map[p_py, p_px]
        # Względne nachylenie: (H_sondy - H_auta) / dystans_sondy
        relative_slopes = (probe_heights - car_height) / self.probe_dists
        normalized_slope = np.clip(relative_slopes / self.max_slope, -1.0, 1.0)

        return SensorReading(
            lidar_distances=normalized_lidar,
            probe_mu=normalized_mu,
            probe_slope=normalized_slope,
            ray_endpoints=ray_endpoints,
            ray_hits=ray_hits,
            probe_coords=probe_coords,
            probe_raw_mu=probe_raw_mu
        )
