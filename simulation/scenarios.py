"""
Wspólne definicje tras (scenariuszy) dla treningu i ewaluacji.

Dzięki temu PPO, NEAT i skrypt ewaluacji korzystają z tych samych map
i tego samego punktu startowego (linia startu = spawn_point).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from typing import Iterable, List, Optional, Tuple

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

    # --- Zestaw do treningu na wielu trasach (MultiTrackEnv) i oceny zero-shot na trasach nieznanych ---
    # Trasy treningowe
    "train_01_basic": Scenario(image="train_01_basic.png", spawn=(40.0, 60.0, 1.57)),
    "train_02_mixed_grip": Scenario(image="train_02_mixed_grip.png", spawn=(30.0, 90.0, -2.09)),
    # Mapy wysokości train_03/test_03: wygładzone 16-bit; max_height dobrane tak, by 95. percentyl
    # nachylenia na torze wynosił ok. 10% (jak track_02_teren_10). Wartości z wcześniejszej wersji
    # (50 m i 30 m) dawały nachylenia 40-130%, nieprzejezdne przy realnych współczynnikach tarcia.
    "train_03_hills": Scenario(image="train_03_hills.png", spawn=(30.0, 65.0, -2.35),
                               heightmap="train_03_heightmap.png", max_height=3.5),
    # Trasy testowe (nie są używane w treningu)
    "test_01_geometry": Scenario(image="test_01_geometry.png", spawn=(32.5, 100.0, -1.57)),
    "test_02_grip_traps": Scenario(image="test_02_grip_traps.png", spawn=(150.0, 80.0, -3.14)),
    "test_03_elevations": Scenario(image="test_03_elevation.png", spawn=(70.0, 30.0, 0.0),
                                   heightmap="test_03_heightmap.png", max_height=5.1),
    "test_04_shortcuts": Scenario(image="test_04_shortcuts.png", spawn=(160.0, 263.5, -3.14)),
}

# Podział na zbiory treningowy i testowy (ocena zero-shot na trasach niewidzianych w treningu)
TRAIN_SCENARIOS: Tuple[str, ...] = ("train_01_basic", "train_02_mixed_grip", "train_03_hills")
TEST_SCENARIOS: Tuple[str, ...] = ("test_01_geometry", "test_02_grip_traps", "test_03_elevations",
                                   "test_04_shortcuts")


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

# Aliasy grup tras (można je podawać w --scenario zamiast nazw tras)
SCENARIO_GROUPS = {
    "train": TRAIN_SCENARIOS,
    "test": TEST_SCENARIOS,
    "multitrack": TRAIN_SCENARIOS + TEST_SCENARIOS,
    "all": tuple(SCENARIOS.keys()),
}
SCENARIO_CHOICES = sorted(SCENARIOS) + sorted(SCENARIO_GROUPS)


def resolve_scenarios(names: Iterable[str]) -> List[str]:
    """Rozwija aliasy grup ('train', 'test', 'multitrack', 'all') i usuwa duplikaty z zachowaniem kolejności."""
    resolved: List[str] = []
    for name in names:
        for item in SCENARIO_GROUPS.get(name, (name,)):
            if item not in SCENARIOS:
                raise ValueError(f"Nieznany scenariusz: '{item}'. Dostępne: {SCENARIO_CHOICES}")
            if item not in resolved:
                resolved.append(item)
    return resolved


def expand_variants(names: Iterable[str], include_reverse: bool = False) -> List[Tuple[str, bool]]:
    """Lista wariantów (nazwa_trasy, reverse); z include_reverse każda trasa także w przeciwnym kierunku."""
    variants: List[Tuple[str, bool]] = []
    for sc in resolve_scenarios(names):
        variants.append((sc, False))
        if include_reverse:
            variants.append((sc, True))
    return variants


def variant_label(name: str, reverse: bool = False) -> str:
    """Etykieta wariantu do logów i plików wynikowych (np. 'track_02' lub 'track_02_rev')."""
    return name + ("_rev" if reverse else "")


def get_spawn(name: str, reverse: bool = False) -> Tuple[float, float, float]:
    """(x, y, heading) startu; reverse=True obraca kierunek jazdy o 180 stopni (linia startu ta sama)."""
    x, y, heading = SCENARIOS[name].spawn
    if reverse:
        heading = math.atan2(-math.sin(heading), -math.cos(heading))
    return (x, y, heading)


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


def make_env(name: str, track: Optional[Track] = None, mu_scale: float = 1.0, reverse: bool = False,
             **env_kwargs) -> CarEnv:
    """Tworzy CarEnv dla scenariusza (spawn_point ze scenariusza; reverse=True - jazda w przeciwnym kierunku)."""
    if track is None:
        track = make_track(name, mu_scale=mu_scale)
    return CarEnv(track=track, spawn_point=get_spawn(name, reverse=reverse), **env_kwargs)


def make_training_env(variants, **env_kwargs):
    """
    Środowisko treningowe dla listy wariantów [(nazwa, reverse)]: CarEnv dla jednego wariantu,
    MultiTrackEnv (losowanie trasy przy każdym reset) dla kilku.
    """
    variants = list(variants)
    if len(variants) == 1:
        name, rev = variants[0]
        return make_env(name, reverse=rev, **env_kwargs)
    from simulation.envs.multi_track_env import MultiTrackEnv
    return MultiTrackEnv(variants, **env_kwargs)
