"""The genetic algorithm: score a population on tracks, then breed the next one.

Fitness per track, for a car that ends with course fraction p in [0, 1]:
    p, plus 1 for finishing, plus up to 0.5 more the faster it finished.
A genome's fitness is the mean over the tracks it was scored on.
"""

from dataclasses import dataclass

import numpy as np

from evo.network import Network
from sim.car import CarParams
from sim.fleet import FINISHED, Fleet
from sim.sensors import Sensors
from sim.track import Track


@dataclass(frozen=True)
class GAConfig:
    population: int = 100
    elite: int = 10
    tournament: int = 5
    mutation_rate: float = 0.1
    mutation_sd: float = 0.1
    init_sd: float = 0.5
    stall_seconds: float = 3.0
    time_limit: float = 40.0
    finish_bonus: float = 1.0
    speed_bonus: float = 0.5


def fitness_from_fleet(fleet: Fleet, config: GAConfig) -> np.ndarray:
    finished = fleet.status == FINISHED
    speed = np.where(finished, 1.0 - fleet.end_times() / config.time_limit, 0.0)
    return fleet.progress() + finished * config.finish_bonus + speed * config.speed_bonus


def simulate(
    network: Network,
    genomes: np.ndarray,
    track: Track,
    sensors: Sensors,
    config: GAConfig,
    params: CarParams | None = None,
    on_step=None,
) -> Fleet:
    """Drive every genome's car on one track until all have crashed, finished or run out of time."""
    fleet = Fleet(
        track,
        len(genomes),
        params or CarParams(),
        stall_seconds=config.stall_seconds,
        time_limit=config.time_limit,
    )
    actions = np.zeros((len(genomes), 2))
    while not fleet.done:
        live = np.flatnonzero(fleet.active)
        actions[live] = network.forward(genomes[live], fleet.observe(sensors, live)[live])
        fleet.step(actions[:, 0], actions[:, 1])
        if on_step is not None:
            on_step(fleet)
    return fleet


def run_generation(
    network: Network,
    genomes: np.ndarray,
    tracks: list[Track],
    sensors: Sensors,
    config: GAConfig,
    on_step=None,
) -> np.ndarray:
    scores = [fitness_from_fleet(simulate(network, genomes, t, sensors, config, on_step=on_step), config) for t in tracks]
    return np.mean(scores, axis=0)


def tournament_pick(fitness: np.ndarray, size: int, rng: np.random.Generator) -> int:
    contenders = rng.choice(len(fitness), size=size, replace=False)
    return int(contenders[np.argmax(fitness[contenders])])


def next_generation(genomes: np.ndarray, fitness: np.ndarray, config: GAConfig, rng: np.random.Generator) -> np.ndarray:
    """Top genomes survive unchanged; the rest are tournament-picked parents, crossed and mutated."""
    order = np.argsort(fitness)[::-1]
    children = [genomes[i].copy() for i in order[: config.elite]]
    while len(children) < len(genomes):
        mother = genomes[tournament_pick(fitness, config.tournament, rng)]
        father = genomes[tournament_pick(fitness, config.tournament, rng)]
        child = np.where(rng.random(genomes.shape[1]) < 0.5, mother, father)
        mutate = rng.random(genomes.shape[1]) < config.mutation_rate
        child = child + mutate * rng.normal(0.0, config.mutation_sd, genomes.shape[1])
        children.append(child)
    return np.array(children)
