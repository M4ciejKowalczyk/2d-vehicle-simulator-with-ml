"""
Nagrywa przejazd agenta (PPO lub NEAT) do pliku MP4 - np. do maila lub prezentacji.
Wymaga ffmpeg w PATH. Działa też bez monitora (SDL_VIDEODRIVER=dummy).

    python -m simulation.record_video --algo ppo  --model models/ppo_track_02/best_model.zip --out ppo.mp4
    python -m simulation.record_video --algo neat --model models/best_neat_genome.pkl --out neat.mp4 --seconds 40
"""
from __future__ import annotations

import argparse
import subprocess

import numpy as np

from simulation.evaluate import DEFAULT_NEAT_CONFIG, load_agent
from simulation.scenarios import SCENARIOS, make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=["ppo", "neat"])
    p.add_argument("--model", required=True)
    p.add_argument("--neat-config", default=DEFAULT_NEAT_CONFIG)
    p.add_argument("--scenario", default="track_02", choices=sorted(SCENARIOS))
    p.add_argument("--mu-scale", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=40.0, help="Długość nagrania (czas symulacji)")
    p.add_argument("--out", default="run.mp4")
    args = p.parse_args()

    import pygame

    agent = load_agent(args.algo, args.model, args.neat_config)
    env = make_env(args.scenario, mu_scale=args.mu_scale, render_mode="human",
                   max_episode_steps=10 ** 9, action_mode=agent.action_mode)
    obs, _ = env.reset(seed=0)


    class _NoWaitClock:  # bez czekania na czas rzeczywisty
        def tick(self, *a, **k):
            return 0

    env.viewer.clock = _NoWaitClock()

    fps = int(round(1.0 / (env.dt * env.frame_skip)))
    w, h = env.viewer.width, env.viewer.height
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-vf", "scale=960:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "23", "-preset", "veryfast", args.out],
        stdin=subprocess.PIPE,
    )
    n_frames = int(args.seconds * fps)
    info = {}
    for _ in range(n_frames):
        obs, _, terminated, truncated, info = env.step(agent.act(obs))
        frame = pygame.surfarray.array3d(pygame.display.get_surface()).transpose(1, 0, 2)
        ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
        if terminated or truncated:
            for _ in range(fps):  # sekunda stopklatki po wyjeździe z toru
                ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
            break
    ffmpeg.stdin.close()
    ffmpeg.wait()
    env.close()
    print(f"Zapisano {args.out} | okrążenia: {info.get('laps')} | czasy: "
          f"{[round(t, 2) for t in info.get('lap_times', [])]} | wyjazd: {info.get('offtrack')}")


if __name__ == "__main__":
    main()
