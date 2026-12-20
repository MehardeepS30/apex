"""The driving simulator as a Gymnasium environment, so any RL library can train on it.

    env = DriveEnv(mode="sensors")   # observation: 9 sensor readings + speed
    env = DriveEnv(mode="pixels")    # observation: an 84x84 car-centred camera image

Each reset picks a random track (loops and hairpins by default) from a pool
that keeps being refreshed with brand-new tracks, so the agent can't memorise
a layout and resets stay fast. Actions are throttle and steer in [-1, 1], held
for `action_repeat` physics steps (4 steps of 1/60 s, so 15 decisions a second).

Reward per decision, with the course length normalised to 10 points:
    10 * (progress gained) - 0.005, then -5 for a crash or +10 for finishing.
Driving backwards loses progress, so it is never rewarded.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from evaluation.benchmark import time_limit_for
from rl.camera import Camera, CameraConfig
from sim.generator import generate_track, training_seed
from sim.race import Race, Status
from sim.sensors import Sensors, observe_many
from sim.track import Track

PROGRESS_SCALE = 10.0
STEP_COST = 0.005
CRASH_PENALTY = 5.0
FINISH_BONUS = 10.0


def course_progress(race: Race) -> float:
    """Fraction of the course done, with partial credit toward the next checkpoint (as in the Fleet)."""
    gates, targets = race.gates, race.targets
    mids = (gates[:, :2] + gates[:, 2:]) / 2
    if race.gates_passed >= race.total_gates:
        return 1.0
    target = targets[race.gates_passed]
    previous = 0 if race.gates_passed == 0 else targets[race.gates_passed - 1]
    span = max(float(np.linalg.norm(mids[target] - mids[previous])), 1e-9)
    left = float(np.linalg.norm(mids[target] - race.car.position))
    partial = float(np.clip(1.0 - left / span, 0.0, 1.0))
    return (race.gates_passed + partial) / race.total_gates


class DriveEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "sensors",
        kinds: tuple[str, ...] = ("loop", "hairpin"),
        difficulty: tuple[float, float] = (0.0, 1.0),
        action_repeat: int = 4,
        track: Track | None = None,
        camera: CameraConfig = CameraConfig(),
        pool_size: int = 48,
        refresh: float = 0.2,
    ) -> None:
        if mode not in ("sensors", "pixels"):
            raise ValueError("mode must be 'sensors' or 'pixels'")
        self.mode = mode
        self.kinds = kinds
        self.difficulty = difficulty
        self.action_repeat = action_repeat
        self.fixed_track = track
        self.camera_config = camera
        self.sensors = Sensors()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        if mode == "sensors":
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.sensors.count + 1,), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(0, 255, shape=(camera.size, camera.size, 1), dtype=np.uint8)
        self.pool_size = pool_size
        self.refresh = refresh
        self.pool: list[Track] = []
        self.cameras: dict[int, Camera] = {}
        self.race: Race | None = None
        self.camera: Camera | None = None

    def _fresh_track(self) -> Track:
        kind = self.kinds[int(self.np_random.integers(len(self.kinds)))]
        level = float(self.np_random.uniform(*self.difficulty))
        return generate_track(np.random.default_rng(training_seed(self.np_random)), level, kind)

    def _new_track(self) -> Track:
        if self.fixed_track is not None:
            return self.fixed_track
        if len(self.pool) < self.pool_size:
            self.pool.append(self._fresh_track())
            return self.pool[-1]
        slot = int(self.np_random.integers(len(self.pool)))
        if self.np_random.random() < self.refresh:
            self.cameras.pop(id(self.pool[slot]), None)
            self.pool[slot] = self._fresh_track()
        return self.pool[slot]

    def _camera_for(self, track: Track) -> Camera:
        if id(track) not in self.cameras:
            self.cameras[id(track)] = Camera(track, self.camera_config)
        return self.cameras[id(track)]

    def _observation(self) -> np.ndarray:
        car = self.race.car
        if self.mode == "sensors":
            walls = self.race.track.wall_grid(self.sensors.max_range).gather(car.position)
            return observe_many(
                car.position[None, :], np.array([car.heading]), np.array([car.speed]), car.params.max_speed, walls, self.sensors
            )[0]
        return self.camera.image(car.position, car.heading)[:, :, None]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.pool.clear()
            self.cameras.clear()
        track = (options or {}).get("track") or self._new_track()
        self.race = Race(track, stall_seconds=3.0, time_limit=time_limit_for(track))
        self.camera = self._camera_for(track) if self.mode == "pixels" else None
        self._progress = course_progress(self.race)
        return self._observation(), {}

    def step(self, action):
        throttle, steer = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        for _ in range(self.action_repeat):
            if self.race.step(throttle, steer) is not Status.DRIVING:
                break
        progress = course_progress(self.race)
        reward = PROGRESS_SCALE * (progress - self._progress) - STEP_COST
        self._progress = progress
        status = self.race.status
        terminated = status in (Status.CRASHED, Status.FINISHED)
        truncated = status is Status.STALLED
        if status is Status.CRASHED:
            reward -= CRASH_PENALTY
        elif status is Status.FINISHED:
            reward += FINISH_BONUS
        info = {"status": status.value, "progress": progress, "time": self.race.elapsed}
        return self._observation(), float(reward), terminated, truncated, info
