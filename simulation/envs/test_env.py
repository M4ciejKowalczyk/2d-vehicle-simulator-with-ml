import time
import numpy as np
from gymnasium.utils.env_checker import check_env

from simulation.engine.track import Track
from simulation.envs.car_env import CarEnv


def main():
    print("1. Wczytywanie mapy toru...")
    track = Track(
        image_path="./simulation/assets/test_track_g.png",
        heightmap_img_path="./simulation/assets/test_heightmap_g.png",
        ppm=10,
        max_height=50.0
    )

    print("2. Walidacja zgodności ze standardem Gymnasium (check_env)...")
    # Spawn na torze (domyślny (15, 30) leżał na trawie, przez co każdy epizod kończył się po 1 kroku)
    env = CarEnv(track=track, spawn_point=(15.0, 50.0, 1.57), render_mode=None)
    check_env(env, skip_render_check=True)
    print("   [OK] Środowisko przeszło walidację Gymnasium bez błędów!")

    print("\n3. Benchmark wydajności w trybie Headless (10 000 kroków agenta)...")
    obs, info = env.reset(seed=42)
    print(f"   Wymiar wektora obserwacji: {obs.shape} (dtype: {obs.dtype})")
    print(f"   Wymiar przestrzeni akcji:  {env.action_space.shape}")

    num_steps = 10_000
    episodes = 0
    start_time = time.perf_counter()

    for _ in range(num_steps):
        # Lekka preferencja jazdy do przodu podczas losowego testu
        # Akcja [skręt, gaz, hamulec]; preferencja gazu nad hamulcem podczas losowego testu
        action = env.action_space.sample()
        action[1] = np.clip(action[1] + 0.5, -1.0, 1.0)
        action[2] = np.clip(action[2] - 0.5, -1.0, 1.0)

        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            episodes += 1
            obs, info = env.reset()

    elapsed = time.perf_counter() - start_time
    steps_per_sec = num_steps / elapsed
    sim_time_ratio = (num_steps * env.dt * env.frame_skip) / elapsed

    print(f"   Czas wykonania: {elapsed:.2f} s ({episodes} pełnych epizodów)")
    print(f"   Wydajność:      {steps_per_sec:,.0f} kroków agenta / sekundę")
    print(f"   Przyspieszenie: {sim_time_ratio:,.1f}x szybciej niż czas rzeczywisty!")

    env.close()


if __name__ == "__main__":
    main()