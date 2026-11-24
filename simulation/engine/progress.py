"""
Pomiar postępu pojazdu wzdłuż toru.

Dla każdego punktu nawierzchni przejezdnej wyznaczana jest odległość geodezyjna
(najkrótsza droga po torze, bez przejazdu przez trawę) od linii startu, mierzona
w kierunku jazdy. Dzięki temu:
  * nagroda może być liczona za rzeczywisty postęp po trasie, a nie za samą
    prędkość wzdłużną (jazda w kółko lub tyłem nie daje nagrody),
  * da się wykryć ukończenie okrążenia i zmierzyć jego czas,
  * oba algorytmy (PPO i NEAT) można oceniać tą samą miarą.

Mapa liczona jest raz dla pary (tor, punkt startowy) na zmniejszonej siatce
(domyślnie 0.5 m na komórkę) algorytmem Dijkstry z 8-sąsiedztwem.
"""
from __future__ import annotations

import heapq
import math
from typing import Tuple

import numpy as np


class TrackProgress:
    def __init__(
        self,
        track,
        start: Tuple[float, float, float],
        offtrack_surface_ids: Tuple[int, ...] = (1,),
        cell_size: float = 0.5,
    ):
        """
        :param track: Obiekt Track.
        :param start: (x, y, heading) punktu startowego w metrach / radianach.
                      Linia startu przechodzi przez ten punkt prostopadle do heading.
        :param offtrack_surface_ids: ID nawierzchni nieprzejezdnych (granica toru).
        :param cell_size: Rozmiar komórki siatki w metrach.
        """
        self.cell_size = float(cell_size)
        sx, sy, sh = (float(v) for v in start)

        # --- 1. Siatka komórek przejezdnych (próbkowanie środka komórki) ---
        world_w = track.width / track.ppm
        world_h = track.height / track.ppm
        self.nx = int(math.ceil(world_w / self.cell_size))
        self.ny = int(math.ceil(world_h / self.cell_size))

        cx = (np.arange(self.nx) + 0.5) * self.cell_size  # środki komórek [m]
        cy = (np.arange(self.ny) + 0.5) * self.cell_size
        px = np.clip((cx * track.ppm).astype(np.int32), 0, track.width - 1)
        py = np.clip((cy * track.ppm).astype(np.int32), 0, track.height - 1)
        surf = track.surface_map[np.ix_(py, px)]  # (ny, nx)
        drivable = ~np.isin(surf, np.array(offtrack_surface_ids))

        ix0, iy0 = int(sx / self.cell_size), int(sy / self.cell_size)
        if not (0 <= ix0 < self.nx and 0 <= iy0 < self.ny) or not drivable[iy0, ix0]:
            raise ValueError(
                f"Punkt startowy ({sx:.1f}, {sy:.1f}) nie leży na nawierzchni przejezdnej."
            )

        # --- 2. Linia startu: odcinek prostopadły do kierunku jazdy ---
        fwd = np.array([math.cos(sh), math.sin(sh)])
        perp = np.array([-fwd[1], fwd[0]])
        t_lim = []
        for sign in (-1.0, 1.0):
            t = 0.0
            while True:
                t_next = t + 0.25 * self.cell_size
                qx, qy = sx + sign * t_next * perp[0], sy + sign * t_next * perp[1]
                jx, jy = int(qx / self.cell_size), int(qy / self.cell_size)
                if not (0 <= jx < self.nx and 0 <= jy < self.ny) or not drivable[jy, jx]:
                    break
                t = t_next
                if t > 200.0:  # zabezpieczenie dla otwartych map
                    break
            t_lim.append(sign * t)
        t_min, t_max = min(t_lim), max(t_lim)

        # Współrzędne komórek w układzie linii startu: s - wzdłuż jazdy, t - w poprzek
        gx, gy = np.meshgrid(cx - sx, cy - sy)
        s = gx * fwd[0] + gy * fwd[1]
        t = gx * perp[0] + gy * perp[1]
        margin = 3.0 * self.cell_size
        in_band = (t >= t_min - margin) & (t <= t_max + margin)

        # Bariera o grubości 1.5 komórki: krok 8-sąsiedztwa zmienia s maks. o ~1.41 komórki,
        # więc nie da się jej "przeskoczyć" po przekątnej.
        barrier = drivable & in_band & (s <= 0.0) & (s >= -1.5 * self.cell_size)
        seeds = drivable & in_band & (s > 0.0) & (s <= 1.5 * self.cell_size)
        behind = drivable & in_band & (s < -1.5 * self.cell_size) & (s >= -3.0 * self.cell_size)

        # --- 3. Dijkstra od linii startu w kierunku jazdy ---
        passable = drivable & ~barrier
        dist = np.full((self.ny, self.nx), np.inf, dtype=np.float64)
        heap = []
        for jy, jx in zip(*np.nonzero(seeds)):
            d0 = float(s[jy, jx])
            dist[jy, jx] = d0
            heap.append((d0, int(jy), int(jx)))
        heapq.heapify(heap)

        c = self.cell_size
        diag = c * math.sqrt(2.0)
        neighbours = [(-1, 0, c), (1, 0, c), (0, -1, c), (0, 1, c),
                      (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag)]
        ny, nx = self.ny, self.nx
        while heap:
            d, jy, jx = heapq.heappop(heap)
            if d > dist[jy, jx]:
                continue
            for dy, dx, w in neighbours:
                ky, kx = jy + dy, jx + dx
                if 0 <= ky < ny and 0 <= kx < nx and passable[ky, kx]:
                    nd = d + w
                    if nd < dist[ky, kx]:
                        dist[ky, kx] = nd
                        heapq.heappush(heap, (nd, ky, kx))

        # --- 4. Długość okrążenia i domknięcie mapy przy linii startu ---
        behind_vals = dist[behind & np.isfinite(dist)] + np.abs(s[behind & np.isfinite(dist)])
        if behind_vals.size == 0:
            raise ValueError(
                "Nie udało się domknąć pętli: tor nie tworzy zamkniętego okrążenia "
                "albo punkt startowy leży zbyt blisko krawędzi."
            )
        self.lap_length = float(np.median(behind_vals))

        # Komórki bariery dostają postęp tuż przed metą (L + s, gdzie s <= 0)
        dist[barrier] = self.lap_length + s[barrier]
        dist[~np.isfinite(dist)] = np.nan
        self.progress_map = dist.astype(np.float32)

    # ------------------------------------------------------------------
    def at(self, x: float, y: float) -> float:
        """Postęp [m] od linii startu w punkcie (x, y); NaN poza torem."""
        jx = int(x / self.cell_size)
        jy = int(y / self.cell_size)
        if 0 <= jx < self.nx and 0 <= jy < self.ny:
            return float(self.progress_map[jy, jx])
        return float("nan")

    def wrap_delta(self, p_new: float, p_old: float) -> float:
        """Przyrost postępu z uwzględnieniem przejazdu przez linię startu."""
        delta = p_new - p_old
        half = 0.5 * self.lap_length
        if delta < -half:
            delta += self.lap_length
        elif delta > half:
            delta -= self.lap_length
        return delta

    # ------------------------------------------------------------------
    def centerline(self, step_m: float = 2.0) -> np.ndarray:
        """
        Przybliżona linia środkowa toru: środki ciężkości komórek o postępie w [p, p + step_m).
        Zwraca tablicę (N, 2) punktów [m] uporządkowanych w kierunku jazdy (wynik zapamiętywany).
        """
        cache = self.__dict__.setdefault("_centerline_cache", {})
        if step_m not in cache:
            pm = self.progress_map
            pts = []
            for p in np.arange(0.0, self.lap_length, step_m):
                jy, jx = np.nonzero((pm >= p) & (pm < p + step_m))
                if len(jx):
                    pts.append(((jx.mean() + 0.5) * self.cell_size, (jy.mean() + 0.5) * self.cell_size))
            cache[step_m] = np.array(pts)
        return cache[step_m]

    @classmethod
    def for_track(cls, track, start, offtrack_surface_ids=(1,), cell_size=0.5) -> "TrackProgress":
        """Zwraca mapę postępu z pamięci podręcznej obiektu Track (liczona raz na proces)."""
        cache = track.__dict__.setdefault("_progress_cache", {})
        key = (tuple(round(float(v), 3) for v in start), tuple(offtrack_surface_ids), cell_size)
        if key not in cache:
            cache[key] = cls(track, start, offtrack_surface_ids, cell_size)
        return cache[key]
