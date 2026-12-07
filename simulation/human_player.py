"""
Tryb manualny: jazda człowieka (klawiatura lub kontroler) w tym samym środowisku i na tych samych zasadach
co agenci (wyjazd dwoma kołami na trawę kończy przejazd). Służy do testowania fizyki oraz do pomiaru
punktu odniesienia (human baseline).

    python -m simulation.human_player                                   # swobodna jazda po track_02
    python -m simulation.human_player --scenario track_02_zones         # trasa ze strefami nawierzchni
    python -m simulation.human_player --laps 3 --out results/human.csv  # pomiar: 3 okrążenia, zapis do CSV

Sterowanie: W/strzałka w górę - gaz, S/strzałka w dół - hamulec, A/D lub strzałki - skręt.
Przejazd startuje po pierwszym wciśnięciu gazu. Zamknięcie okna lub Ctrl+C kończy program.
"""
from __future__ import annotations

import argparse
import os

from simulation.evaluate import HumanAgent, append_rows, run_episode
from simulation.scenarios import SCENARIOS, make_env, make_track


def main():
    p = argparse.ArgumentParser(description="Jazda manualna / pomiar czasu okrążeń człowieka")
    p.add_argument("--scenario", default="track_02", choices=sorted(SCENARIOS))
    p.add_argument("--mu-scale", type=float, default=1.0, help="Mnożnik przyczepności wszystkich nawierzchni")
    p.add_argument("--laps", type=int, default=None, help="Zakończ przejazd po tylu okrążeniach")
    p.add_argument("--attempts", type=int, default=0, help="Liczba przejazdów (0 = bez limitu)")
    p.add_argument("--out", default=None, help="CSV z wynikami (format jak simulation.evaluate)")
    p.add_argument("--name", default="human", help="Etykieta kierowcy w kolumnie 'model' pliku CSV")
    args = p.parse_args()

    os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")
    track = make_track(args.scenario, mu_scale=args.mu_scale)
    env = make_env(args.scenario, track=track, render_mode="human", max_episode_steps=10 ** 9)
    agent = HumanAgent()
    print(f"Trasa {args.scenario} (okrążenie {env.progress.lap_length:.1f} m). Wciśnij gaz, aby ruszyć.")

    attempt = 0
    try:
        while args.attempts == 0 or attempt < args.attempts:
            r = run_episode(agent, env, seed=attempt, max_laps=args.laps, wait_for_input=True)
            r.update(algo="human", model=args.name, scenario=args.scenario, mu_scale=args.mu_scale,
                     episode=attempt, seed=attempt, randomize_spawn=0,
                     lap_length_m=round(env.progress.lap_length, 1))
            laps_txt = ", ".join(f"{t:.2f}" for t in env.lap_times) or "-"
            end = "wyjazd z toru" if r["offtrack"] else ("utknięcie" if r["stuck"] else "koniec")
            print(f"Przejazd {attempt + 1}: okrążenia {r['laps']} | czasy [s]: {laps_txt} | "
                  f"postęp {r['progress_m']:.1f} m | w poślizgu {100 * r['sliding_frac']:.0f}% czasu | {end}")
            if args.out:
                append_rows(args.out, [r])
            attempt += 1
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
