"""Many cars on one track at once, all in NumPy arrays.

The same rules as Race, applied to N cars in one call per step: physics, wall
crashes, ordered checkpoints, finish, stall and time limits. Cars never touch
each other. Neuroevolution runs a whole population through a Fleet.
"""

from dataclasses import dataclass, field

import numpy as np

from sim.car import DT, CarParams, body_corners, corner_segments, next_speed, turn_rate, wrap_angle
from sim.geometry import segments_intersect, segments_intersect_pairwise
from sim.grid import WallGrid
from sim.race import Status
from sim.sensors import Sensors, observe_many
from sim.track import Track

STATUS_CODES = list(Status)
DRIVING, CRASHED, FINISHED, STALLED = (STATUS_CODES.index(s) for s in Status)


@dataclass
class Fleet:
    track: Track
    count: int
    params: CarParams = field(default_factory=CarParams)
    stall_seconds: float | None = 3.0
    time_limit: float | None = 40.0
    dt: float = DT

    def __post_init__(self) -> None:
        if self.params.max_step_distance(self.dt) >= self.params.width:
            raise ValueError("car could tunnel through a wall in one step; lower max_speed or dt")
        self.walls = self.track.wall_segments()
        self.gates = self.track.checkpoints()
        order = list(range(1, len(self.gates)))
        self.targets = np.array(order + [0] if self.track.closed else order)
        self.gate_mids = (self.gates[:, :2] + self.gates[:, 2:]) / 2
        reach = float(np.hypot(self.params.length, self.params.width)) / 2 + self.params.max_step_distance(self.dt)
        self.crash_grid = self.track.wall_grid(reach)
        self.reset()

    def sensor_grid(self, sensors: Sensors) -> WallGrid:
        return self.track.wall_grid(sensors.max_range)

    def reset(self) -> None:
        position, heading = self.track.start_pose()
        self.positions = np.tile(position, (self.count, 1))
        self.headings = np.full(self.count, heading)
        self.speeds = np.zeros(self.count)
        self.status = np.full(self.count, DRIVING)
        self.gates_passed = np.zeros(self.count, dtype=int)
        self.steps = 0
        self.steps_since_progress = np.zeros(self.count, dtype=int)
        self.end_step = np.zeros(self.count, dtype=int)

    @property
    def total_gates(self) -> int:
        return len(self.targets)

    @property
    def active(self) -> np.ndarray:
        return self.status == DRIVING

    @property
    def done(self) -> bool:
        return not self.active.any()

    def corners(self) -> np.ndarray:
        return body_corners(self.positions, self.headings, self.params)

    def observe(self, sensors: Sensors, which: np.ndarray | None = None) -> np.ndarray:
        """Network inputs (N, R + 1); only the cars in `which` are computed, the rest stay zero."""
        which = np.arange(self.count) if which is None else which
        obs = np.zeros((self.count, sensors.count + 1), dtype=np.float32)
        if which.size:
            positions = self.positions[which]
            walls = self.sensor_grid(sensors).gather(positions)
            obs[which] = observe_many(
                positions, self.headings[which], self.speeds[which], self.params.max_speed, walls, sensors
            )
        return obs

    def step(self, throttle: np.ndarray, steer: np.ndarray) -> None:
        live = np.flatnonzero(self.active)
        if live.size == 0:
            return
        throttle = np.clip(np.asarray(throttle, dtype=float)[live], -1.0, 1.0)
        steer = np.clip(np.asarray(steer, dtype=float)[live], -1.0, 1.0)
        previous = self.positions[live].copy()
        speed = next_speed(self.speeds[live], throttle, self.params, self.dt)
        heading = wrap_angle(self.headings[live] + turn_rate(speed, steer, self.params) * self.dt)
        position = previous + np.column_stack([np.cos(heading), np.sin(heading)]) * (speed * self.dt)[:, None]
        self.speeds[live], self.headings[live], self.positions[live] = speed, heading, position
        self.steps += 1
        self.steps_since_progress[live] += 1

        crashed = self._hits_wall(position, heading)
        self.status[live[crashed]] = CRASHED
        self.speeds[live[crashed]] = 0.0

        moving = live[~crashed]
        if moving.size:
            gates = self.gates[self.targets[self.gates_passed[moving]]]
            motion = np.hstack([previous[~crashed], self.positions[moving]])
            crossed = moving[segments_intersect_pairwise(motion, gates)]
            self.gates_passed[crossed] += 1
            self.steps_since_progress[crossed] = 0
            self.status[crossed[self.gates_passed[crossed] == self.total_gates]] = FINISHED

        still = live[self.status[live] == DRIVING]
        out = np.zeros(still.size, dtype=bool)
        if self.stall_seconds is not None:
            out |= self.steps_since_progress[still] * self.dt >= self.stall_seconds
        if self.time_limit is not None:
            out |= self.steps * self.dt >= self.time_limit
        self.status[still[out]] = STALLED
        ended = live[self.status[live] != DRIVING]
        self.end_step[ended] = self.steps

    def _hits_wall(self, positions: np.ndarray, headings: np.ndarray) -> np.ndarray:
        segments = corner_segments(body_corners(positions, headings, self.params))
        return segments_intersect(segments, self.crash_grid.gather(positions)).any(axis=(1, 2))

    def progress(self) -> np.ndarray:
        """Fraction of the course done per car, counting part of the way to the next gate."""
        passed = self.gates_passed.astype(float)
        partial = np.zeros(self.count)
        going = self.gates_passed < self.total_gates
        if going.any():
            idx = np.flatnonzero(going)
            target = self.targets[self.gates_passed[idx]]
            prev_index = np.where(self.gates_passed[idx] == 0, 0, self.targets[np.maximum(self.gates_passed[idx] - 1, 0)])
            span = np.linalg.norm(self.gate_mids[target] - self.gate_mids[prev_index], axis=1)
            left = np.linalg.norm(self.gate_mids[target] - self.positions[idx], axis=1)
            partial[idx] = np.clip(1.0 - left / np.maximum(span, 1e-9), 0.0, 1.0)
        return (passed + partial) / self.total_gates

    def end_times(self) -> np.ndarray:
        return self.end_step * self.dt
