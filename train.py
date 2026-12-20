"""Train cars to drive with neuroevolution.

    python train.py --track tracks/grand_prix.json --generations 60 --watch
    python train.py --random --generations 80          fresh random tracks every generation

Every generation, the whole population drives the track at once, each car
controlled by its own network. The best ones survive and breed the next
generation. Results go to runs/<name>/:
    log.csv       best and mean fitness, finishers and time per generation
    best.npz      the best network so far (load it with play.py)
    first.npz     the best network of generation 1, for a before/after replay
"""

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from evo.ga import GAConfig, fitness_from_fleet, next_generation, simulate
from evo.network import Network, save_genome
from sim.fleet import FINISHED, Fleet
from sim.sensors import Sensors
from sim.track import Track

LOG_FIELDS = ["generation", "best_fitness", "mean_fitness", "finished", "best_progress", "best_lap_s", "seconds"]


def parse_hidden(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in text.split(",") if n.strip())


@dataclass
class Watcher:
    """Live Pygame view of a generation: every car, with the leader highlighted and its sensor rays drawn."""

    tracks: list[Track]
    every: int = 2
    running: bool = True
    generation: int = 0
    best_so_far: float = 0.0
    _frame: int = 0
    _setup: dict = field(default_factory=dict)

    def start(self) -> None:
        import pygame

        from drive import WINDOW_SIZE
        from render import Painter

        pygame.init()
        self._setup = {
            "pygame": pygame,
            "screen": pygame.display.set_mode(WINDOW_SIZE),
            "painter": Painter(WINDOW_SIZE),
            "font": pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 17),
            "sensors": Sensors(),
        }
        pygame.display.set_caption("Neuroevolution")

    def __call__(self, fleet: Fleet) -> None:
        self._frame += 1
        if not self.running or self._frame % self.every:
            return
        from render import CAR, GHOST, draw_panel
        from sim.car import Car

        pygame, screen, painter = self._setup["pygame"], self._setup["screen"], self._setup["painter"]
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                self.running = False
        painter.draw_track(screen, fleet.track)
        alive = np.flatnonzero(fleet.active)
        progress = fleet.progress()
        leader = int(alive[np.argmax(progress[alive])]) if alive.size else int(np.argmax(progress))
        for i in alive:
            if i != leader:
                painter.draw_car(screen, Car(fleet.positions[i], fleet.headings[i], params=fleet.params), GHOST)
        lead_car = Car(fleet.positions[leader], fleet.headings[leader], fleet.speeds[leader], fleet.params)
        painter.draw_sensors(screen, lead_car, fleet.walls, self._setup["sensors"])
        painter.draw_car(screen, lead_car, CAR)
        lines = [
            f"generation {self.generation}    alive {alive.size}/{fleet.count}    time {fleet.steps * fleet.dt:5.1f} s",
            f"leader {progress[leader]:4.0%} of the course    best fitness so far {self.best_so_far:.3f}    Esc stops",
        ]
        draw_panel(screen, self._setup["font"], lines, progress=float(progress[leader]))
        pygame.display.flip()

    def stop(self) -> None:
        if self._setup:
            self._setup["pygame"].quit()


def train(
    tracks: list[Track],
    network: Network,
    config: GAConfig,
    generations: int,
    out: Path,
    seed: int,
    watcher: Watcher | None = None,
    log=print,
) -> tuple[np.ndarray, float]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sensors = Sensors()
    genomes = network.random_genomes(config.population, rng, config.init_sd)
    best_genome, best_fitness = genomes[0], -np.inf
    with open(out / "log.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LOG_FIELDS)
        for generation in range(1, generations + 1):
            started = time.perf_counter()
            if watcher is not None:
                watcher.generation = generation
            fleets = [simulate(network, genomes, t, sensors, config, on_step=watcher) for t in tracks]
            fitness = np.mean([fitness_from_fleet(f, config) for f in fleets], axis=0)
            finished = np.mean([f.status == FINISHED for f in fleets], axis=0)
            progress = np.mean([f.progress() for f in fleets], axis=0)
            top = int(np.argmax(fitness))
            laps = [f.end_times()[top] for f in fleets if f.status[top] == FINISHED]
            lap = float(np.mean(laps)) if len(laps) == len(fleets) else float("nan")
            if generation == 1:
                save_genome(out / "first.npz", network, genomes[top])
            if fitness[top] > best_fitness:
                best_genome, best_fitness = genomes[top].copy(), float(fitness[top])
                save_genome(out / "best.npz", network, best_genome)
            if watcher is not None:
                watcher.best_so_far = best_fitness
            seconds = time.perf_counter() - started
            row = [generation, fitness[top], fitness.mean(), int(round(finished.sum())), progress[top], lap, seconds]
            writer.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
            handle.flush()
            lap_text = f"lap {lap:5.2f} s" if lap == lap else "no lap yet"
            log(
                f"gen {generation:3d}  best {fitness[top]:.3f}  mean {fitness.mean():.3f}  "
                f"finished {int(round(finished.sum())):3d}/{config.population}  best car {progress[top]:4.0%}  "
                f"{lap_text}  ({seconds:.1f} s)"
            )
            if watcher is not None and not watcher.running:
                log("Stopped from the live view.")
                break
            genomes = next_generation(genomes, fitness, config, rng)
    return best_genome, best_fitness


def train_random(args) -> None:
    from multiprocessing import Pool

    from evo.random_training import Curriculum, train_on_random_tracks

    from evo.network import load_genome

    sensors = Sensors()
    network = Network((sensors.count + 1, *args.hidden, 2))
    init_genome = None
    if args.init is not None:
        network, init_genome = load_genome(args.init)
    config = GAConfig(population=args.population)
    hidden = "-".join(map(str, network.sizes[1:-1])) or "none"
    name = args.name or f"random_h{hidden}_s{args.seed}"
    out = Path("runs") / name
    print(f"Training {network.sizes} ({network.genome_size} weights) on random tracks into {out}")
    with Pool(args.workers) as pool:
        _, best = train_on_random_tracks(
            network,
            config,
            args.generations,
            out,
            args.seed,
            args.tracks_per_generation,
            curriculum=Curriculum(start=args.start_difficulty, maximum=args.max_difficulty),
            init_genome=init_genome,
            kinds=tuple(k.strip() for k in args.kinds.split(",") if k.strip()),
            pool=pool,
        )
    print(f"Best validation finish rate {best:.0%}. Watch it: python play.py {out / 'best.npz'} tracks/grand_prix.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train driving networks with a genetic algorithm")
    parser.add_argument("--track", action="append", type=Path, help="track JSON; repeat to train on several")
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument(
        "--hidden", type=parse_hidden, default=None, help="hidden layer sizes, e.g. 16 or 16,8 (default 16, or 8 with --random)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit", type=float, default=40.0, help="seconds each car gets per track")
    parser.add_argument("--name", default=None, help="run folder name under runs/")
    parser.add_argument("--watch", action="store_true", help="show every car live while training (slower)")
    parser.add_argument("--random", action="store_true", help="train on fresh random tracks every generation")
    parser.add_argument("--tracks-per-generation", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4, help="processes for --random (one track each)")
    parser.add_argument("--max-difficulty", type=float, default=1.2, help="where the --random curriculum stops")
    parser.add_argument("--init", type=Path, default=None, help="--random: start from this saved network instead of random weights")
    parser.add_argument("--start-difficulty", type=float, default=0.0, help="--random: where the curriculum starts")
    parser.add_argument(
        "--kinds", default="loop,hairpin", help="random track kinds to train on, cycled: loop, hairpin or loop,hairpin"
    )
    args = parser.parse_args()
    if args.random:
        args.hidden = (8,) if args.hidden is None else args.hidden
        train_random(args)
        return
    args.hidden = (16,) if args.hidden is None else args.hidden

    track_paths = args.track or [Path("tracks/grand_prix.json")]
    tracks = [Track.load(p) for p in track_paths]
    sensors = Sensors()
    network = Network((sensors.count + 1, *args.hidden, 2))
    config = GAConfig(population=args.population, time_limit=args.time_limit)
    name = args.name or f"{track_paths[0].stem}_h{'-'.join(map(str, args.hidden)) or 'none'}_s{args.seed}"
    out = Path("runs") / name
    watcher = Watcher(tracks) if args.watch else None
    if watcher is not None:
        watcher.start()
    print(f"Training {network.sizes} ({network.genome_size} weights) on {[p.name for p in track_paths]} into {out}")
    try:
        _, best = train(tracks, network, config, args.generations, out, args.seed, watcher)
    finally:
        if watcher is not None:
            watcher.stop()
    print(f"Best fitness {best:.3f}. Watch it: python play.py {out / 'best.npz'} {track_paths[0]}")


if __name__ == "__main__":
    main()
