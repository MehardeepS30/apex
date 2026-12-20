"""Neuroevolution on fresh random tracks, so the network learns to drive, not to memorise.

Every generation draws new training tracks, so no layout can be learned by
heart. A curriculum starts with gentle tracks and raises the difficulty each
time the best network finishes most of its tracks. Every few generations the
elite networks are scored on 20 fixed validation tracks and the best of them is
kept; the 50 held-out test tracks are only ever reported, never used to choose.
"""

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluation.benchmark import benchmark, time_limit_for
from evo.ga import GAConfig, fitness_from_fleet, next_generation, simulate
from evo.network import Network, save_genome
from sim.fleet import FINISHED
from sim.generator import (
    HAIRPIN_TEST_SEEDS,
    HAIRPIN_VALIDATION_SEEDS,
    TEST_SEEDS,
    VALIDATION_SEEDS,
    generate_track,
    held_out_tracks,
    training_seed,
)
from sim.sensors import Sensors
from sim.track import Track

LOG_FIELDS = [
    "generation",
    "difficulty",
    "best_fitness",
    "mean_fitness",
    "best_train_finished",
    "validation_finish_rate",
    "test_finish_rate",
    "hairpin_test_finish_rate",
    "seconds",
]


@dataclass(frozen=True)
class Curriculum:
    start: float = 0.0
    step: float = 0.1
    raise_when_finished: float = 0.75
    spread: float = 0.4
    maximum: float = 1.0

    def track_difficulties(self, level: float, count: int, rng: np.random.Generator) -> np.ndarray:
        """Mostly at the current level, with some easier tracks mixed in so earlier skills aren't forgotten."""
        return rng.uniform(max(0.0, level - self.spread), level, count) if level > 0 else np.zeros(count)

    def next_level(self, level: float, best_finished_fraction: float) -> float:
        if best_finished_fraction >= self.raise_when_finished:
            return min(self.maximum, level + self.step)
        return level


def validation_key(scores, index: int) -> tuple[float, float]:
    """Rank by finish rate first, then by how fast the finished laps were."""
    lap = scores.mean_lap_time[index]
    return float(scores.finish_rate[index]), -float(lap) if lap == lap else -np.inf


def score_on_track(network: Network, genomes: np.ndarray, track: Track, sensors: Sensors, config: GAConfig):
    per_track = GAConfig(**{**config.__dict__, "time_limit": time_limit_for(track)})
    fleet = simulate(network, genomes, track, sensors, per_track)
    return fitness_from_fleet(fleet, per_track), fleet.status == FINISHED


def train_on_random_tracks(
    network: Network,
    config: GAConfig,
    generations: int,
    out: Path,
    seed: int,
    tracks_per_generation: int = 4,
    validate_every: int = 10,
    kinds: tuple[str, ...] = ("loop",),
    init_genome: np.ndarray | None = None,
    curriculum: Curriculum = Curriculum(),
    pool=None,
    log=print,
) -> tuple[np.ndarray, float]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sensors = Sensors()
    validation = held_out_tracks(VALIDATION_SEEDS)
    test = held_out_tracks(TEST_SEEDS)
    hairpin_test: list[Track] = []
    if "hairpin" in kinds:
        validation += held_out_tracks(HAIRPIN_VALIDATION_SEEDS, "hairpin")
        hairpin_test = held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")
    if init_genome is None:
        genomes = network.random_genomes(config.population, rng, config.init_sd)
    else:
        noise = rng.normal(0.0, config.mutation_sd, (config.population, network.genome_size))
        noise[0] = 0.0
        genomes = np.asarray(init_genome)[None, :] + noise
    level = curriculum.start
    best_genome, best_validation, best_key = genomes[0].copy(), -1.0, (-1.0, -np.inf)
    with open(out / "log.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(LOG_FIELDS)
        for generation in range(1, generations + 1):
            started = time.perf_counter()
            difficulties = curriculum.track_difficulties(level, tracks_per_generation, rng)
            tracks = [
                generate_track(np.random.default_rng(training_seed(rng)), d, kinds[i % len(kinds)])
                for i, d in enumerate(difficulties)
            ]
            jobs = [(network, genomes, t, sensors, config) for t in tracks]
            results = pool.starmap(score_on_track, jobs) if pool is not None else [score_on_track(*j) for j in jobs]
            fitness = np.mean([r[0] for r in results], axis=0)
            finished = np.mean([r[1] for r in results], axis=0)
            top = int(np.argmax(fitness))
            if generation == 1:
                save_genome(out / "first.npz", network, genomes[top])
            validation_rate = test_rate = hairpin_rate = float("nan")
            if generation % validate_every == 0 or generation == generations:
                elites = genomes[np.argsort(fitness)[::-1][: config.elite]]
                scores = benchmark(network, elites, validation, sensors, pool)
                keys = [validation_key(scores, i) for i in range(len(elites))]
                pick = max(range(len(elites)), key=lambda i: keys[i])
                validation_rate = float(scores.finish_rate[pick])
                if keys[pick] > best_key:
                    best_genome, best_validation, best_key = elites[pick].copy(), validation_rate, keys[pick]
                    save_genome(out / "best.npz", network, best_genome)
                test_rate = float(benchmark(network, best_genome, test, sensors, pool).finish_rate[0])
                if hairpin_test:
                    hairpin_rate = float(benchmark(network, best_genome, hairpin_test, sensors, pool).finish_rate[0])
            seconds = time.perf_counter() - started
            row = [generation, level, fitness[top], fitness.mean(), finished[top], validation_rate, test_rate, hairpin_rate, seconds]
            writer.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
            handle.flush()
            extra = f"  validation {validation_rate:4.0%}  test {test_rate:4.0%}" if validation_rate == validation_rate else ""
            if hairpin_rate == hairpin_rate:
                extra += f"  hairpin test {hairpin_rate:4.0%}"
            log(
                f"gen {generation:3d}  difficulty {level:.1f}  best {fitness[top]:.3f}  mean {fitness.mean():.3f}  "
                f"best car finished {finished[top]:4.0%} of its tracks{extra}  ({seconds:.1f} s)"
            )
            if generation == generations:
                save_genome(out / "last.npz", network, genomes[top])
            level = curriculum.next_level(level, float(finished[top]))
            genomes = next_generation(genomes, fitness, config, rng)
    return best_genome, best_validation
