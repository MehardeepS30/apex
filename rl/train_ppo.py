"""Train a PPO driver, from the sensors or from the camera image.

    python -m rl.train_ppo --mode sensors --steps 2000000            sanity check, minutes on a CPU
    python -m rl.train_ppo --mode pixels --steps 8000000 --envs 16   the real run, on a GPU

Uses Stable-Baselines3 PPO. Sensors get a small MLP; pixels get the classic
Atari CNN (3 conv layers and a 512-unit layer) on the last 4 camera frames.
Every --eval-every steps the policy drives the 30 validation tracks (20 loops,
10 hairpins) and the best one so far is saved as best.zip. TensorBoard logs
go to the same folder: tensorboard --logdir runs/
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np


def make_env(mode: str, seed: int, max_difficulty: float):
    def build():
        from rl.env import DriveEnv

        env = DriveEnv(mode=mode, difficulty=(0.0, max_difficulty))
        env.reset(seed=seed)
        return env

    return build


def validation_tracks():
    from sim.generator import HAIRPIN_VALIDATION_SEEDS, VALIDATION_SEEDS, held_out_tracks

    return held_out_tracks(VALIDATION_SEEDS) + held_out_tracks(HAIRPIN_VALIDATION_SEEDS, "hairpin")


def build_callback(out: Path, mode: str, every: int, tracks):
    from stable_baselines3.common.callbacks import BaseCallback

    from rl.agent import PPOAgent, benchmark_agent

    class ValidationCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.best = (-1.0, -np.inf)
            self.next_check = every
            self.log = open(out / "validation.csv", "w", newline="")
            self.writer = csv.writer(self.log)
            self.writer.writerow(["steps", "finish_rate", "mean_progress", "crash_rate", "seconds"])
            self.started = time.perf_counter()

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_check:
                return True
            self.next_check += every
            self.model.save(out / "latest.zip")
            agent = PPOAgent(out / "latest.zip", mode, device="cpu")
            scores = benchmark_agent(agent, tracks)
            key = (float(scores.finish_rate[0]), float(scores.mean_progress[0]))
            self.writer.writerow([self.num_timesteps, *[f"{v:.4f}" for v in (*key, scores.crash_rate[0])], int(time.perf_counter() - self.started)])
            self.log.flush()
            self.logger.record("validation/finish_rate", key[0])
            self.logger.record("validation/progress", key[1])
            if key > self.best:
                self.best = key
                self.model.save(out / "best.zip")
            print(f"{self.num_timesteps:>9,} steps: validation finish {key[0]:.0%}, progress {key[1]:.0%} (best {self.best[0]:.0%})", flush=True)
            return True

        def _on_training_end(self) -> None:
            self.log.close()

    return ValidationCallback()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on the driving environment")
    parser.add_argument("--mode", choices=["sensors", "pixels"], default="sensors")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--n-steps", type=int, default=256, help="steps per env per update")
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--max-difficulty", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--subproc", action="store_true", help="one process per env (faster on many cores)")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecMonitor

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    out = Path("runs") / (args.name or f"ppo_{args.mode}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    builders = [make_env(args.mode, args.seed * 1000 + i, args.max_difficulty) for i in range(args.envs)]
    vec = SubprocVecEnv(builders) if args.subproc else DummyVecEnv(builders)
    vec = VecMonitor(vec)
    if args.mode == "pixels":
        vec = VecFrameStack(vec, n_stack=4, channels_order="last")
        policy, policy_kwargs = "CnnPolicy", {}
    else:
        policy, policy_kwargs = "MlpPolicy", {"net_arch": [64, 64]}
    model = PPO(
        policy,
        vec,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=512,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(out),
        seed=args.seed,
        device=device,
        verbose=0,
    )
    params = sum(p.numel() for p in model.policy.parameters())
    print(f"PPO {args.mode} on {device}: {params:,} parameters, {args.envs} envs, {args.steps:,} steps, logging to {out}", flush=True)
    callback = build_callback(out, args.mode, args.eval_every, validation_tracks())
    started = time.perf_counter()
    model.learn(total_timesteps=args.steps, callback=callback, progress_bar=False)
    model.save(out / "final.zip")
    hours = (time.perf_counter() - started) / 3600
    print(f"Done in {hours:.2f} h ({args.steps / max(hours, 1e-9) / 3600:,.0f} steps/s). Best: {out / 'best.zip'}")
    vec.close()


if __name__ == "__main__":
    main()
