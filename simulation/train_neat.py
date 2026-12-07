import os
import csv
import time
import pickle
import argparse
import numpy as np
import neat

from simulation.engine.track import Track
from simulation.envs.car_env import CarEnv

class NeatTrainer:
    def __init__(
        self,
        track: Track,
        spawn_point=(15.0, 30.0, 1.57),
        max_steps=1500,
        render_every_n_gen=5,
        save_dir="./models",
        fitness_mode="distance",
        episodes_per_genome=1,
        randomize_spawn=False,
    ):
        self.track = track
        self.spawn_point = spawn_point
        self.max_steps = max_steps
        self.render_every_n_gen = render_every_n_gen
        self.save_dir = save_dir
        self.fitness_mode = fitness_mode
        self.episodes_per_genome = episodes_per_genome
        os.makedirs(self.save_dir, exist_ok=True)

        # Log przebiegu treningu (do krzywych uczenia i porównania budżetu z PPO)
        self.log_path = os.path.join(self.save_dir, "neat_log.csv")
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow([
                "generation", "best_fitness", "mean_fitness", "env_steps", "cum_env_steps",
                "gen_time_s", "cum_time_s", "best_progress_m", "best_laps"
            ])
        self.cum_env_steps = 0
        self.train_start_time = time.perf_counter()
        self.last_info = {}

        self.eval_env = CarEnv(
            track=self.track,
            spawn_point=self.spawn_point,
            max_episode_steps=self.max_steps,
            render_mode=None,
            randomize_spawn=randomize_spawn
        )

        # Osobne środowisko z Pygame do podglądu lidera generacji
        self.render_env = None

        self.generation = 0
        self.all_time_best_fitness = -float("inf")

    def evaluate_single_genome(self, net, env: CarEnv, seed=None) -> float:
        obs, info = env.reset(seed=seed)
        done = False
        total_steer_jerk = 0.0
        prev_steer = 0.0
        total_reward = 0.0

        while not done:
            # Przepuszczenie 28-elementowego wektora obserwacji przez sieć NEAT
            output = net.activate(obs)
            action = np.array(output, dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward

            total_steer_jerk += abs(float(action[1]) - prev_steer)
            prev_steer = float(action[1])

        self.last_info = info

        if self.fitness_mode == "reward":
            # Ten sam sygnał, który optymalizuje PPO (suma nagród z CarEnv) - uczciwe porównanie
            return max(0.0, float(total_reward))

         # --- FUNKCJA FITNESS DLA NEAT ---
        # TODO dopracować
        distance = info["distance"]
        steps = max(1, info["steps"])
        avg_speed_bonus = (distance / (steps * env.dt * env.frame_skip)) * 0.5
        smoothness_penalty = (total_steer_jerk / steps) * 2.0

        if distance < 2.0:
            return 0.0

        fitness = distance + avg_speed_bonus - smoothness_penalty
        return max(0.0, float(fitness))


    def eval_genomes(self, genomes, config):
        self.generation += 1
        best_gen_genome = None
        best_gen_fitness = -float("inf")
        best_gen_info = {}
        gen_start = time.perf_counter()
        gen_steps = 0
        fitnesses = []

        for genome_id, genome in genomes:
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            # Kilka przejazdów na genom (przy randomize_spawn - różne starty, te same ziarna dla całej generacji)
            ep_fitness, ep_infos = [], []
            for k in range(self.episodes_per_genome):
                seed = self.generation * 1000 + k if self.episodes_per_genome > 1 else None
                ep_fitness.append(self.evaluate_single_genome(net, self.eval_env, seed=seed))
                ep_infos.append(self.last_info)
                gen_steps += self.last_info.get("steps", 0)
            genome.fitness = float(np.mean(ep_fitness))
            self.last_info = {
                "progress": float(np.mean([i.get("progress", np.nan) for i in ep_infos])),
                "laps": min(i.get("laps", 0) for i in ep_infos),
            }
            fitnesses.append(genome.fitness)

            if genome.fitness > best_gen_fitness:
                best_gen_fitness = genome.fitness
                best_gen_genome = genome
                best_gen_info = self.last_info

        self.cum_env_steps += gen_steps
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow([
                self.generation, f"{best_gen_fitness:.3f}", f"{np.mean(fitnesses):.3f}",
                gen_steps, self.cum_env_steps,
                f"{time.perf_counter() - gen_start:.2f}", f"{time.perf_counter() - self.train_start_time:.2f}",
                f"{best_gen_info.get('progress', float('nan')):.1f}", best_gen_info.get("laps", 0)
            ])

        if best_gen_fitness > self.all_time_best_fitness:
            self.all_time_best_fitness = best_gen_fitness
            best_path = os.path.join(self.save_dir, "best_neat_genome.pkl")
            with open(best_path, "wb") as f:
                pickle.dump(best_gen_genome, f)
            print(f"  --> [NOWY REKORD] Zapisano genom z fitness: {best_gen_fitness:.2f} do {best_path}")

        # Wizualizacja najlepszego osobnika co N generacji
        if self.render_every_n_gen > 0 and (self.generation % self.render_every_n_gen == 0):
            print(f"  --> [PODGLĄD] Generacja {self.generation} | Najlepszy fitness: {best_gen_fitness:.2f}")
            self.showcase_genome(best_gen_genome, config)

    def showcase_genome(self, genome, config):
        if self.render_env is None:
            self.render_env = CarEnv(
                track=self.track,
                spawn_point=self.spawn_point,
                max_episode_steps=self.max_steps,
                render_mode="human"
            )

        net = neat.nn.FeedForwardNetwork.create(genome, config)
        self.evaluate_single_genome(net, self.render_env)

    def close(self):
        self.eval_env.close()
        if self.render_env is not None:
            self.render_env.close()

def run_training(config_path: str, generations: int, render_every: int, fitness_mode: str = "distance",
                 save_dir: str = "./models", episodes_per_genome: int = 1, randomize_spawn: bool = False) -> None:
    track = Track(
        image_path="simulation/assets/track_02.png",
        #heightmap_img_path="./assets/test_heightmap_g.png",
        ppm=10,
       # max_height=50.0
    )

    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    population = neat.Population(config)

    # Dodanie reporterów wypisujących statystyki generacji w konsoli
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    trainer = NeatTrainer(
        track=track,
        spawn_point=(40.0, 60.0, 1.57),
        max_steps=1500,
        render_every_n_gen=render_every,
        fitness_mode=fitness_mode,
        save_dir=save_dir,
        episodes_per_genome=episodes_per_genome,
        randomize_spawn=randomize_spawn,
    )

    try:
        winner = population.run(trainer.eval_genomes, generations)
        print(f"\nTrening zakończony! Najlepszy fitness: {winner.fitness:.2f}")
    finally:
        trainer.close()

def replay_best(config_path: str, genome_path: str) -> None:
    track = Track(
        image_path="simulation/assets/track_02.png",
        #heightmap_img_path="./assets/test_heightmap_g.png",
        ppm=10,
        #max_height=50.0
    )
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    with open(genome_path, "rb") as f:
        genome = pickle.load(f)

    env = CarEnv(track=track, spawn_point=(40.0, 60.0, 1.57), max_episode_steps=2500, render_mode="human")
    net = neat.nn.FeedForwardNetwork.create(genome, config)

    print(f"Odtwarzanie genomu z {genome_path} (Fitness: {getattr(genome, 'fitness', 'N/A')})...")
    try:
        while True:
            obs, _ = env.reset()
            done = False
            while not done:
                action = np.array(net.activate(obs), dtype=np.float32)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            print(f"Koniec przejazdu -> Dystans: {info['distance']:.1f} m | Postęp: {info['progress']:.1f} m | "
                  f"Okrążenia: {info['laps']} | Czasy okrążeń: {[round(t, 2) for t in info['lap_times']]} | "
                  f"Kroki: {info['steps']}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trening i ewaluacja NEAT w symulatorze 2.5D")
    parser.add_argument("--config", type=str, default="simulation/configs/neat_config.txt",
                        help="Ścieżka do pliku neat_config.txt")
    parser.add_argument("--gens", type=int, default=50, help="Liczba generacji do wytrenowania")
    parser.add_argument("--render-every", type=int, default=5,
                        help="Co ile generacji pokazywać przejazd lidera (0 = wyłącz)")
    parser.add_argument("--fitness", type=str, default="distance", choices=["distance", "reward"],
                        help="distance = pierwotna funkcja fitness, reward = suma nagród z CarEnv (jak w PPO)")
    parser.add_argument("--episodes-per-genome", type=int, default=1,
                        help="Liczba przejazdów na genom (fitness = średnia)")
    parser.add_argument("--randomize-spawn", action="store_true",
                        help="Losowy szum pozycji startowej podczas treningu (jak w PPO)")
    parser.add_argument("--save-dir", type=str, default="./models",
                        help="Katalog na best_neat_genome.pkl i neat_log.csv")
    parser.add_argument("--play", action="store_true", help="Odtwórz zapisany najlepszy genom zamiast trenować")
    parser.add_argument("--model", type=str, default="./models/best_neat_genome.pkl",
                        help="Ścieżka do zapisanego genomu")
    args = parser.parse_args()

    if args.play:
        replay_best(args.config, args.model)
    else:
        run_training(args.config, args.gens, args.render_every, args.fitness, args.save_dir,
                     args.episodes_per_genome, args.randomize_spawn)