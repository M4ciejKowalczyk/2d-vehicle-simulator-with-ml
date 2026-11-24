"""
Generator tras (plików PNG w palecie z SURFACE_CONFIG) do badania generalizacji i zmiennej przyczepności.

1) Losowa zamknięta pętla (opcjonalnie ze strefami mokrego asfaltu, żwiru i lodu):
    python -m simulation.track_generator random --seed 1 --out simulation/assets/gen_01.png
    python -m simulation.track_generator random --seed 3 --zones --out simulation/assets/gen_03.png

2) Strefy o obniżonej przyczepności naniesione na istniejącą trasę (ta sama geometria):
    python -m simulation.track_generator zones --scenario track_02 --out simulation/assets/track_02_zones.png

Obok każdego PNG zapisywany jest plik JSON z punktem startowym i skalą, np. gen_01.json:
    {"spawn": [x, y, heading], "ppm": 10}
Pliki gen_*.png z takim JSON-em są automatycznie rejestrowane jako scenariusze w simulation/scenarios.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from simulation.engine.track import SURFACE_CONFIG

ASPHALT, GRASS, ICE, WET, GRAVEL = 0, 1, 2, 3, 4
COLOR = {k: v.color_rgb for k, v in SURFACE_CONFIG.items()}


# ---------------------------------------------------------------------------
# Losowa pętla
# ---------------------------------------------------------------------------
def random_centerline(rng: np.random.Generator, size_m: float, n: int = 720):
    """Zamknięta krzywa r(theta) = R0 * (1 + sum a_k cos(k*theta + phi_k)), k = 2..5 (bez samoprzecięć)."""
    R0 = 0.30 * size_m
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    r = np.ones_like(theta)
    for k in range(2, 6):
        amp = rng.uniform(0.04, 0.22) / (k - 1) ** 0.6
        r += amp * np.cos(k * theta + rng.uniform(0, 2 * math.pi))
    r *= R0
    cx = cy = size_m / 2
    return np.column_stack((cx + r * np.cos(theta), cy + r * np.sin(theta)))


def min_separation(pts: np.ndarray, min_arc_gap: float) -> float:
    """Minimalna odległość między punktami pętli oddalonymi wzdłuż krzywej o więcej niż min_arc_gap [m]."""
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)[:-1]))
    L = seg.sum()
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    gap = np.abs(s[:, None] - s[None, :])
    gap = np.minimum(gap, L - gap)
    d[gap <= min_arc_gap] = np.inf
    return float(d.min())


def min_turn_radius(pts: np.ndarray) -> float:
    """Najmniejszy promień okręgu przez trzy kolejne punkty (promień najciaśniejszego zakrętu) [m]."""
    a, b, c = np.roll(pts, 1, axis=0), pts, np.roll(pts, -1, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    R = ab * bc * ca / np.maximum(2.0 * cross, 1e-9)
    return float(R.min())


def draw_track(pts_m: np.ndarray, width_m: float, size_m: float, ppm: int) -> np.ndarray:
    """Rysuje pętlę jako ciąg kół (gładkie krawędzie) - zwraca mapę ID nawierzchni."""
    size_px = int(size_m * ppm)
    img = Image.new("L", (size_px, size_px), GRASS)
    draw = ImageDraw.Draw(img)
    rad = width_m / 2 * ppm
    # zagęszczenie punktów, żeby nie było "ząbków"
    dense = []
    for i in range(len(pts_m)):
        a, b = pts_m[i], pts_m[(i + 1) % len(pts_m)]
        steps = max(1, int(np.linalg.norm(b - a) * ppm / 2))
        for t in np.linspace(0, 1, steps, endpoint=False):
            dense.append(a + t * (b - a))
    for x, y in dense:
        draw.ellipse((x * ppm - rad, y * ppm - rad, x * ppm + rad, y * ppm + rad), fill=ASPHALT)
    return np.array(img, dtype=np.uint8)


def curvature_along(pts: np.ndarray, window: int) -> np.ndarray:
    """|zmiana kierunku| na odcinku +-window punktów (miara krzywizny zakrętu)."""
    n = len(pts)
    out = np.zeros(n)
    for i in range(n):
        a = pts[(i - window) % n]
        b = pts[i]
        c = pts[(i + window) % n]
        h1 = math.atan2(*(b - a)[::-1])
        h2 = math.atan2(*(c - b)[::-1])
        out[i] = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
    return out


def paint_zones(surface: np.ndarray, centers_m, radii_m, kinds, ppm: int) -> None:
    """Nanosi okrągłe strefy nawierzchni - tylko na asfalt (granice toru bez zmian)."""
    h, w = surface.shape
    yy, xx = np.mgrid[0:h, 0:w]
    for (cx, cy), r, kind in zip(centers_m, radii_m, kinds):
        mask = (xx - cx * ppm) ** 2 + (yy - cy * ppm) ** 2 <= (r * ppm) ** 2
        surface[mask & (surface == ASPHALT)] = kind


def pick_zone_points(pts: np.ndarray, rng: np.random.Generator, n_corners: int = 3, n_straights: int = 1,
                     min_gap_frac: float = 0.12, exclude=()):
    """
    Wybiera środki stref: n_corners najciaśniejszych zakrętów i n_straights odcinków prostych.
    exclude - indeksy punktów (np. start), od których strefy muszą być oddalone o min_gap_frac pętli.
    """
    n = len(pts)
    curv = curvature_along(pts, window=max(3, n // 60))
    min_gap = int(min_gap_frac * n)

    def pick(order, k, taken):
        chosen = []
        for i in order:
            if all(min(abs(i - j), n - abs(i - j)) > min_gap for j in taken + chosen):
                chosen.append(int(i))
            if len(chosen) == k:
                break
        return chosen

    corners = pick(np.argsort(-curv), n_corners, list(exclude))
    straights = pick(np.argsort(curv), n_straights, list(exclude) + corners)
    return corners, straights


def save_track(surface: np.ndarray, out: str, spawn, ppm: int) -> None:
    rgb = np.zeros(surface.shape + (3,), dtype=np.uint8)
    for k, c in COLOR.items():
        rgb[surface == k] = c
    Image.fromarray(rgb, "RGB").save(out)
    meta = {"spawn": [round(float(v), 3) for v in spawn], "ppm": ppm}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)


def generate_random(seed: int, out: str, size_m=200.0, ppm=10, width_m=None, zones=False) -> dict:
    rng = np.random.default_rng(seed)
    width_m = width_m if width_m is not None else float(rng.uniform(15.0, 22.0))
    for _ in range(200):
        pts = random_centerline(rng, size_m)
        # niesąsiednie fragmenty pętli oddzielone pasem trawy >= 8 m, zakręty nie ciaśniejsze niż ~0.7 szerokości
        sparse = pts[::4]
        if (min_separation(sparse, min_arc_gap=2.5 * (width_m + 8.0)) > width_m + 8.0
                and min_turn_radius(sparse) > 0.7 * width_m):
            break
    else:
        raise RuntimeError("Nie udało się wylosować pętli bez zbliżonych fragmentów - zmień ziarno.")

    surface = draw_track(pts, width_m, size_m, ppm)

    # Start na odcinku najbardziej prostym, kierunek zgodny z kolejnością punktów
    curv = curvature_along(pts, window=10)
    i0 = int(np.argmin(curv))
    if zones:
        # strefy z dala od startu (ruszanie z miejsca na lodzie kończyłoby epizod jako "utknięcie")
        corners, straights = pick_zone_points(pts, rng, exclude=[i0])
        kinds = [WET, GRAVEL, WET][:len(corners)] + [ICE] * len(straights)
        radii = [0.8 * width_m] * len(corners) + [0.6 * width_m] * len(straights)
        paint_zones(surface, [pts[i] for i in corners + straights], radii, kinds, ppm)

    d = pts[(i0 + 3) % len(pts)] - pts[(i0 - 3) % len(pts)]
    spawn = (pts[i0][0], pts[i0][1], math.atan2(d[1], d[0]))
    save_track(surface, out, spawn, ppm)
    return {"out": out, "spawn": spawn, "width_m": width_m, "ppm": ppm}


# ---------------------------------------------------------------------------
# Strefy na istniejącej trasie
# ---------------------------------------------------------------------------
def centerline_from_progress(progress, step_m: float = 2.0) -> np.ndarray:
    """Przybliżona linia środkowa (patrz TrackProgress.centerline)."""
    return progress.centerline(step_m)


def add_zones_to_scenario(scenario: str, out: str, seed: int = 0) -> dict:
    from simulation.scenarios import SCENARIOS, make_track
    from simulation.engine.progress import TrackProgress

    sc = SCENARIOS[scenario]
    track = make_track(scenario)
    progress = TrackProgress(track, sc.spawn)
    pts = centerline_from_progress(progress)
    rng = np.random.default_rng(seed)
    corners, straights = pick_zone_points(pts, rng, n_corners=3, n_straights=1, exclude=[0])
    # szerokość toru w miejscu strefy ~ zasięg komórek o tym samym postępie
    kinds = [WET, GRAVEL, WET] + [ICE]
    radii = [10.0, 10.0, 10.0, 7.0]
    surface = track.surface_map.copy()
    paint_zones(surface, [pts[i] for i in corners + straights], radii, kinds, track.ppm)
    save_track(surface, out, sc.spawn, track.ppm)
    names = {WET: "mokro", GRAVEL: "żwir", ICE: "lód"}
    return {"out": out, "zones": [(names[k], round(float(pts[i][0]), 1), round(float(pts[i][1]), 1))
                                  for k, i in zip(kinds, corners + straights)]}


def main():
    ap = argparse.ArgumentParser(description="Generator tras")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("random", help="losowa zamknięta pętla")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--size", type=float, default=200.0, help="Rozmiar mapy [m]")
    r.add_argument("--ppm", type=int, default=10)
    r.add_argument("--width", type=float, default=None, help="Szerokość toru [m] (domyślnie losowa 15-22)")
    r.add_argument("--zones", action="store_true", help="Dodaj strefy mokrego asfaltu, żwiru i lodu")
    z = sub.add_parser("zones", help="strefy nawierzchni na istniejącej trasie")
    z.add_argument("--scenario", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "random":
        print(generate_random(args.seed, args.out, args.size, args.ppm, args.width, args.zones))
    else:
        print(add_zones_to_scenario(args.scenario, args.out, args.seed))


if __name__ == "__main__":
    main()
