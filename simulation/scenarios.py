"""
Wspólne definicje tras (scenariuszy) dla treningu i ewaluacji.

Dzięki temu PPO, NEAT i skrypt ewaluacji korzystają z tych samych map
i tego samego punktu startowego (linia startu = spawn_point).
"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Optional, Tuple

from simulation.engine.track import Track
from simulation.envs.car_env import CarEnv

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


@dataclasses.dataclass(frozen=True)
class Scenario:
    image: str
    spawn: Tuple[float, float, float]  # (x [m], y [m], heading [rad])
    heightmap: Optional[str] = None
    max_height: float = 15.0
    ppm: int = 10


SCENARIOS = {
    # Trasa referencyjna (ta sama, na której trenowany był NEAT)
    "track_02": Scenario(image="track_02.png", spawn=(40.0, 60.0, 1.57)),
    # Trasa referencyjna bez plam lodu (sama geometria, asfalt) - do badań pomocniczych
    "track_02_clean": Scenario(image="track_02_clean.png", spawn=(40.0, 60.0, 1.57)),
    # Trasa referencyjna z lokalnymi strefami: mokry asfalt i żwir w zakrętach, lód na prostej
    # (ta sama geometria i linia startu co track_02; plik z simulation.track_generator zones)
    "track_02_zones": Scenario(image="track_02_zones.png", spawn=(40.0, 60.0, 1.57)),
    # Inna geometria (pętla z ciasnymi zakrętami), skala 0.2 m/px -> szerokość toru ~16 m
    "track_01": Scenario(image="track_01.png", spawn=(24.6, 100.0, 1.57), ppm=5),
    # Pierścień ze wzniesieniami
    "test_track_g": Scenario(image="test_track_g.png", spawn=(15.0, 50.0, 1.57),
                             heightmap="test_heightmap_g.png", max_height=50.0),
    # Trasa referencyjna na pofałdowanym terenie (mapa wysokości 16-bit, fale 45-110 m); liczba w nazwie to
    # 95. percentyl nachylenia na torze w %, maksymalne nachylenie jest ok. 1,15 razy większe
    "track_02_teren_5": Scenario(image="track_02.png", spawn=(40.0, 60.0, 1.57),
                                 heightmap="track_02_hills.png", max_height=1.86),
    "track_02_teren_10": Scenario(image="track_02.png", spawn=(40.0, 60.0, 1.57),
                                  heightmap="track_02_hills.png", max_height=3.71),
    "track_02_teren_15": Scenario(image="track_02.png", spawn=(40.0, 60.0, 1.57),
                                  heightmap="track_02_hills.png", max_height=5.57),
    # Szeroka pętla z dużymi strefami lodu
    "test_track_ice": Scenario(image="test_track_ice.png", spawn=(9.0, 50.0, 1.57)),
}


def _register_generated() -> None:
    """Dodaje trasy gen_*.png z pliku JSON obok (punkt startowy i skala) - patrz simulation/track_generator.py."""
    for fname in sorted(os.listdir(ASSETS_DIR)):
        name, ext = os.path.splitext(fname)
        meta_path = os.path.join(ASSETS_DIR, name + ".json")
        if ext == ".png" and name.startswith("gen_") and os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            SCENARIOS[name] = Scenario(image=fname, spawn=tuple(meta["spawn"]), ppm=int(meta.get("ppm", 10)))


_register_generated()


def curriculum_mu_range(progress: float, start: float, final=(1.0, 1.0), frac: float = 0.5):
    """
    Curriculum przyczepności: w pierwszej części treningu (ułamek `frac` budżetu) przedział mnożnika mu
    przechodzi liniowo od (start, start) do `final`, potem pozostaje równy `final`.
    :param progress: postęp treningu w [0, 1] (kroki środowiska / budżet)
    """
    q = min(1.0, max(0.0, progress / frac)) if frac > 0 else 1.0
    lo, hi = final
    return (start + (lo - start) * q, start + (hi - start) * q)


def make_track(name: str, mu_scale: float = 1.0) -> Track:
    """Wczytuje tor. mu_scale < 1 obniża przyczepność wszystkich nawierzchni (test zmiennej trakcji)."""
    sc = SCENARIOS[name]
    track = Track(
        image_path=os.path.join(ASSETS_DIR, sc.image),
        heightmap_img_path=os.path.join(ASSETS_DIR, sc.heightmap) if sc.heightmap else None,
        ppm=sc.ppm,
        max_height=sc.max_height,
    )
    if mu_scale != 1.0:
        # Kopia konfiguracji tylko dla tego toru (SURFACE_CONFIG pozostaje bez zmian)
        track.surface_config = {
            k: dataclasses.replace(v, mu=v.mu * mu_scale) for k, v in track.surface_config.items()
        }
    return track


def make_env(name: str, track: Optional[Track] = None, mu_scale: float = 1.0, **env_kwargs) -> CarEnv:
    """Tworzy CarEnv dla scenariusza (spawn_point brany ze scenariusza)."""
    if track is None:
        track = make_track(name, mu_scale=mu_scale)
    return CarEnv(track=track, spawn_point=SCENARIOS[name].spawn, **env_kwargs)
