"""A small fully connected network stored as one flat weight vector per car.

Layer sizes are a tuple such as (10, 16, 2): inputs, hidden layers, outputs.
Hidden layers and the output use tanh, so both outputs land in [-1, 1],
which is exactly the throttle and steer range the car takes.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Network:
    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.sizes) < 2 or min(self.sizes) < 1:
            raise ValueError("need at least an input and an output layer, each with one unit or more")

    @property
    def layer_shapes(self) -> list[tuple[int, int]]:
        return list(zip(self.sizes[:-1], self.sizes[1:]))

    @property
    def genome_size(self) -> int:
        return sum(n_in * n_out + n_out for n_in, n_out in self.layer_shapes)

    def random_genomes(self, count: int, rng: np.random.Generator, scale: float = 0.5) -> np.ndarray:
        return rng.normal(0.0, scale, (count, self.genome_size))

    def unpack(self, genomes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per layer, weights (P, in, out) and biases (P, out) as views into the genomes."""
        genomes = np.atleast_2d(genomes)
        layers, start = [], 0
        for n_in, n_out in self.layer_shapes:
            weights = genomes[:, start : start + n_in * n_out].reshape(-1, n_in, n_out)
            start += n_in * n_out
            biases = genomes[:, start : start + n_out]
            start += n_out
            layers.append((weights, biases))
        return layers

    def forward(self, genomes: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Genomes (P, G) and one observation per genome (P, inputs) to actions (P, outputs)."""
        x = np.atleast_2d(np.asarray(obs, dtype=float))
        for weights, biases in self.unpack(genomes):
            x = np.tanh(np.einsum("pi,pio->po", x, weights) + biases)
        return x

    def to_dict(self) -> dict:
        return {"sizes": list(self.sizes)}


def save_genome(path, network: Network, genome: np.ndarray) -> None:
    np.savez(path, sizes=np.array(network.sizes), genome=np.asarray(genome))


def load_genome(path) -> tuple[Network, np.ndarray]:
    data = np.load(path)
    return Network(tuple(int(n) for n in data["sizes"])), data["genome"]
