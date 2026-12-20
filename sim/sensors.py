"""Ray-cast distance sensors: what the car can "see" of the walls.

Each ray starts at the car's centre and points at a fixed angle from its
heading (positive angles to the right, as with steering). A reading is the
distance to the nearest wall along the ray divided by the range, so 0 means
touching and 1 means nothing within range. These readings, plus the car's
speed, are the network's input in Stage 2.
"""

from dataclasses import dataclass, field

import numpy as np

from sim.car import Car


def default_angles() -> np.ndarray:
    return np.radians([-90.0, -60.0, -30.0, -10.0, 0.0, 10.0, 30.0, 60.0, 90.0])


@dataclass(frozen=True)
class Sensors:
    angles: np.ndarray = field(default_factory=default_angles)
    max_range: float = 220.0

    @property
    def count(self) -> int:
        return len(self.angles)

    def directions(self, car: Car) -> np.ndarray:
        """Unit ray directions as (R, 2)."""
        return self.directions_many(np.array([car.heading]))[0]

    def directions_many(self, headings: np.ndarray) -> np.ndarray:
        """Unit ray directions as (N, R, 2) for N headings."""
        world = np.asarray(headings, dtype=float)[:, None] + np.asarray(self.angles)[None, :]
        return np.stack([np.cos(world), np.sin(world)], axis=-1)

    def distances_many(self, positions: np.ndarray, headings: np.ndarray, walls: np.ndarray) -> np.ndarray:
        """Distances as (N, R) for N cars, every ray against every wall in one go.

        Walls are either shared, (W, 4), or per car, (N, K, 4), as a WallGrid gathers them.
        """
        positions = np.asarray(positions, dtype=float)
        per_car = walls if walls.ndim == 3 else walls[None, :, :]
        rays = self.directions_many(headings)[:, :, None, :]
        offsets = (per_car[..., 2:] - per_car[..., :2])[:, None, :, :]
        rel = (per_car[..., :2] - positions[:, None, :])[:, None, :, :]
        denom = rays[..., 0] * offsets[..., 1] - rays[..., 1] * offsets[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (rel[..., 0] * offsets[..., 1] - rel[..., 1] * offsets[..., 0]) / denom
            u = (rel[..., 0] * rays[..., 1] - rel[..., 1] * rays[..., 0]) / denom
        hit = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        nearest = np.where(hit, t, np.inf).min(axis=-1)
        return np.minimum(nearest, self.max_range)

    def distances(self, car: Car, walls: np.ndarray) -> np.ndarray:
        """Distance in pixels to the nearest wall along each ray, capped at max_range."""
        return self.distances_many(car.position[None, :], np.array([car.heading]), walls)[0]

    def read(self, car: Car, walls: np.ndarray) -> np.ndarray:
        """Normalised readings in [0, 1]."""
        return self.distances(car, walls) / self.max_range

    def hit_points(self, car: Car, walls: np.ndarray) -> np.ndarray:
        """Where each ray ends, for drawing: the wall it hits or its full range."""
        return car.position + self.directions(car) * self.distances(car, walls)[:, None]


def observe_many(
    positions: np.ndarray, headings: np.ndarray, speeds: np.ndarray, max_speed: float, walls: np.ndarray, sensors: Sensors
) -> np.ndarray:
    """Network inputs as (N, R + 1): readings followed by speed as a fraction of top speed."""
    readings = sensors.distances_many(positions, headings, walls) / sensors.max_range
    return np.column_stack([readings, np.asarray(speeds) / max_speed]).astype(np.float32)


def observe(car: Car, walls: np.ndarray, sensors: Sensors) -> np.ndarray:
    """The network input for one car: sensor readings followed by speed as a fraction of top speed."""
    return observe_many(
        car.position[None, :], np.array([car.heading]), np.array([car.speed]), car.params.max_speed, walls, sensors
    )[0]
