import numpy as np

from sim.race import Race
from sim.sensors import Sensors


def follow_centerline(race: Race, lookahead: int = 6, cruise: float = 160.0) -> tuple[float, float]:
    """A hand-written test driver: steer at a point a little ahead on the centerline."""
    line = race.track.centerline
    car = race.car
    nearest = int(np.argmin(np.linalg.norm(line - car.position, axis=1)))
    target_index = nearest + lookahead
    target = line[target_index % len(line)] if race.track.closed else line[min(target_index, len(line) - 1)]
    if not race.track.closed and target_index >= len(line):
        target = line[-1] + (line[-1] - line[-2]) * (target_index - len(line) + 1)
    to_target = target - car.position
    error = np.arctan2(to_target[1], to_target[0]) - car.heading
    error = (error + np.pi) % (2 * np.pi) - np.pi
    steer = float(np.clip(2.5 * error, -1.0, 1.0))
    throttle = 1.0 if car.speed < cruise else 0.0
    return throttle, steer


def run(race: Race, controller, max_steps: int = 20_000):
    while not race.done and race.steps < max_steps:
        race.step(*controller(race))
    return race.status


def follow_by_sensors(race: Race, sensors: Sensors, gain: float = 2.5, cruise: float = 150.0) -> tuple[float, float]:
    """A hand-written driver that only uses the sensor readings: keep the walls balanced, slow down when they close in."""
    readings = sensors.read(race.car, race.track.wall_segments())
    middle = sensors.count // 2
    left, right = readings[:middle][::-1], readings[middle + 1 :]
    steer = float(np.clip(gain * (right.mean() - left.mean()), -1.0, 1.0))
    ahead = readings[middle - 1 : middle + 2].min()
    target = cruise * min(1.0, 0.35 + ahead)
    throttle = 1.0 if race.car.speed < target else -0.5
    return throttle, steer
