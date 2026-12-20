"""Drive with a trained PPO policy, one track at a time, and score it like the neuroevolution cars."""

from collections import deque
from pathlib import Path

import numpy as np

from evaluation.benchmark import Scores
from rl.env import DriveEnv
from sim.race import Status
from sim.track import Track

FRAME_STACK = 4


class PPOAgent:
    def __init__(self, path: Path, mode: str, device: str = "auto") -> None:
        from stable_baselines3 import PPO

        self.model = PPO.load(str(path), device=device)
        self.mode = mode
        self.frames: deque = deque(maxlen=FRAME_STACK)

    def reset(self, observation: np.ndarray) -> None:
        self.frames.clear()
        for _ in range(FRAME_STACK):
            self.frames.append(observation)

    def act(self, observation: np.ndarray) -> np.ndarray:
        if self.mode == "pixels":
            self.frames.append(observation)
            observation = np.concatenate(list(self.frames), axis=-1)
        action, _ = self.model.predict(observation, deterministic=True)
        return action

    def drive(self, track: Track, env: DriveEnv | None = None) -> DriveEnv:
        env = env or DriveEnv(mode=self.mode, track=track)
        observation, _ = env.reset(options={"track": track})
        self.reset(observation)
        done = False
        while not done:
            observation, _, terminated, truncated, _ = env.step(self.act(observation))
            done = terminated or truncated
        return env


def benchmark_agent(agent: PPOAgent, tracks: list[Track]) -> Scores:
    """Same Scores as evaluation.benchmark, with one column for the single agent."""
    env = DriveEnv(mode=agent.mode)
    rows = []
    for track in tracks:
        race = agent.drive(track, env).race
        rows.append((race.status is Status.FINISHED, race.progress, race.status is Status.CRASHED, race.elapsed))
    finished, progress, crashed, laps = (np.array(part)[:, None] for part in zip(*rows))
    return Scores(finished, progress, crashed, laps)
