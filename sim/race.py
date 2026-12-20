"""One car on one track: crashes, checkpoint progress, finish and timeouts.

Gate 0 is the start line and the car starts just past it, so the first
target is gate 1. On an open track the run finishes at the last gate.
On a loop it finishes by crossing gate 0 again after every other gate.
Gates only count in order, so cutting back or driving the wrong way earns nothing.
"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from sim.car import DT, Car, CarParams
from sim.geometry import segments_intersect
from sim.track import Track


class Status(Enum):
    DRIVING = "driving"
    CRASHED = "crashed"
    FINISHED = "finished"
    STALLED = "stalled"


@dataclass
class Race:
    track: Track
    params: CarParams = field(default_factory=CarParams)
    stall_seconds: float | None = 4.0
    time_limit: float | None = None
    dt: float = DT

    def __post_init__(self) -> None:
        if self.params.max_step_distance(self.dt) >= self.params.width:
            raise ValueError("car could tunnel through a wall in one step; lower max_speed or dt")
        self.gates = self.track.checkpoints()
        self.targets = self._target_order()
        self.reset()

    def _target_order(self) -> list[int]:
        count = len(self.gates)
        order = list(range(1, count))
        return order + [0] if self.track.closed else order

    def reset(self) -> None:
        position, heading = self.track.start_pose()
        self.car = Car(position, heading, params=self.params)
        self.status = Status.DRIVING
        self.gates_passed = 0
        self.steps = 0
        self.steps_since_progress = 0

    @property
    def done(self) -> bool:
        return self.status is not Status.DRIVING

    @property
    def total_gates(self) -> int:
        return len(self.targets)

    @property
    def next_gate(self) -> int | None:
        return self.targets[self.gates_passed] if self.gates_passed < self.total_gates else None

    @property
    def progress(self) -> float:
        return self.gates_passed / self.total_gates

    @property
    def elapsed(self) -> float:
        return self.steps * self.dt

    def step(self, throttle: float, steer: float) -> Status:
        if self.done:
            return self.status
        previous = self.car.position.copy()
        self.car.step(throttle, steer, self.dt)
        self.steps += 1
        self.steps_since_progress += 1
        if self._hit_wall():
            self.status = Status.CRASHED
            self.car.speed = 0.0
            return self.status
        if self._crossed_next_gate(previous, self.car.position):
            self.gates_passed += 1
            self.steps_since_progress = 0
            if self.gates_passed == self.total_gates:
                self.status = Status.FINISHED
                return self.status
        if self._out_of_time():
            self.status = Status.STALLED
        return self.status

    def _hit_wall(self) -> bool:
        reach = float(np.hypot(self.params.length, self.params.width)) / 2 + self.params.max_step_distance(self.dt)
        nearby = self.track.wall_grid(reach).gather(self.car.position)[0]
        return bool(np.any(segments_intersect(self.car.body_segments(), nearby)))

    def _crossed_next_gate(self, start: np.ndarray, end: np.ndarray) -> bool:
        gate = self.gates[self.next_gate][None, :]
        motion = np.concatenate([start, end])[None, :]
        return bool(segments_intersect(motion, gate)[0, 0])

    def _out_of_time(self) -> bool:
        stalled = self.stall_seconds is not None and self.steps_since_progress * self.dt >= self.stall_seconds
        expired = self.time_limit is not None and self.elapsed >= self.time_limit
        return stalled or expired
