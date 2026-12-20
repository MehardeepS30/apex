"""Car physics: a simple top-down arcade model, in pixels and seconds.

Controls are continuous, both in [-1, 1]:
    throttle   +1 full gas, -1 full brake (then reverse once stopped)
    steer      +1 full right, -1 full left (screen coordinates, y points down)

The same two numbers will later come out of the neural network.
"""

from dataclasses import dataclass, field

import numpy as np

DT = 1.0 / 60.0


@dataclass(frozen=True)
class CarParams:
    length: float = 20.0
    width: float = 10.0
    max_speed: float = 260.0
    max_reverse: float = 60.0
    accel: float = 220.0
    brake: float = 420.0
    rolling_drag: float = 90.0
    max_turn_rate: float = 3.4
    full_turn_speed: float = 60.0

    def max_step_distance(self, dt: float = DT) -> float:
        return self.max_speed * dt


def next_speed(speed, throttle, params: CarParams, dt: float = DT):
    """New speed for one car or many (arrays broadcast). Throttle must already be clipped."""
    speed = np.asarray(speed, dtype=float)
    throttle = np.asarray(throttle, dtype=float)
    choices = [
        speed + params.accel * throttle * dt,
        np.minimum(speed + params.brake * throttle * dt, 0.0),
        np.maximum(speed + params.brake * throttle * dt, 0.0),
        speed + params.accel * throttle * dt,
    ]
    conditions = [
        (throttle > 0.0) & (speed >= 0.0),
        throttle > 0.0,
        (throttle < 0.0) & (speed > 0.0),
        throttle < 0.0,
    ]
    coast = np.sign(speed) * np.maximum(np.abs(speed) - params.rolling_drag * dt, 0.0)
    return np.clip(np.select(conditions, choices, coast), -params.max_reverse, params.max_speed)


def turn_rate(speed, steer, params: CarParams):
    """Heading change per second. Grip fades out near zero speed and flips when reversing."""
    speed = np.asarray(speed, dtype=float)
    grip = np.minimum(np.abs(speed) / params.full_turn_speed, 1.0)
    return np.asarray(steer, dtype=float) * params.max_turn_rate * grip * np.sign(speed)


def wrap_angle(angle):
    return (np.asarray(angle, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def body_corners(position, heading, params: CarParams) -> np.ndarray:
    """Body rectangles as (..., 4, 2): front-left, front-right, back-right, back-left."""
    position = np.asarray(position, dtype=float)
    heading = np.asarray(heading, dtype=float)
    direction = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    side = np.stack([-direction[..., 1], direction[..., 0]], axis=-1)
    forward = direction * (params.length / 2)
    side = side * (params.width / 2)
    return np.stack(
        [position + forward - side, position + forward + side, position - forward + side, position - forward - side],
        axis=-2,
    )


def corner_segments(corners: np.ndarray) -> np.ndarray:
    """Body edges as (..., 4, 4) segments from (..., 4, 2) corners."""
    return np.concatenate([corners, np.roll(corners, -1, axis=-2)], axis=-1)


@dataclass
class Car:
    position: np.ndarray
    heading: float
    speed: float = 0.0
    params: CarParams = field(default_factory=CarParams)

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).copy()
        self.heading = float(self.heading)

    @property
    def direction(self) -> np.ndarray:
        return np.array([np.cos(self.heading), np.sin(self.heading)])

    def step(self, throttle: float, steer: float, dt: float = DT) -> None:
        throttle = float(np.clip(throttle, -1.0, 1.0))
        steer = float(np.clip(steer, -1.0, 1.0))
        self.speed = float(next_speed(self.speed, throttle, self.params, dt))
        self.heading = float(wrap_angle(self.heading + turn_rate(self.speed, steer, self.params) * dt))
        self.position = self.position + self.direction * self.speed * dt

    def corners(self) -> np.ndarray:
        """Body rectangle as (4, 2): front-left, front-right, back-right, back-left."""
        return body_corners(self.position, self.heading, self.params)

    def body_segments(self) -> np.ndarray:
        """The four body edges as (4, 4) segments."""
        return corner_segments(self.corners())
