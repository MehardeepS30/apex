"""Score a trained PPO policy (.zip) on the held-out tracks, like evaluation.benchmark does for the neuroevolution cars.

    python -m rl.benchmark models/ppo_sensors.zip
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

from rl.agent import PPOAgent, benchmark_agent
from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks
from sim.track import Track

HAND_DRAWN = ("tracks/grand_prix.json", "tracks/sample_loop.json", "tracks/hand_drawn.json", "tracks/his_editor_track.json")


def detect_mode(path: Path) -> str:
    probe = PPOAgent(path, "sensors", device="cpu")
    return "pixels" if len(probe.model.observation_space.shape) == 3 else "sensors"


def score(job: tuple[str, str, str]) -> tuple[str, object]:
    path, mode, name = job
    if name == "loops":
        tracks = held_out_tracks(TEST_SEEDS)
    elif name == "hairpins":
        tracks = held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")
    else:
        hand = [Track.load(Path(p)) for p in HAND_DRAWN]
        tracks = hand + [Track(t.control_points[::-1].copy(), t.width, t.closed) for t in hand]
    return name, benchmark_agent(PPOAgent(Path(path), mode, device="cpu"), tracks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a PPO policy on the held-out tracks")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    mode = detect_mode(args.model)
    with Pool(3) as pool:
        results = dict(pool.map(score, [(str(args.model), mode, n) for n in ("loops", "hairpins", "hand")]))
    loops, pins, hand = results["loops"], results["hairpins"], results["hand"]
    print(
        f"{args.model} ({mode}): {loops.finish_rate[0]:.0%} of {len(loops.finished)} unseen loop tracks "
        f"(crashed {loops.crash_rate[0]:.0%}, mean lap {loops.mean_lap_time[0]:.1f} s); "
        f"{pins.finish_rate[0]:.0%} of {len(pins.finished)} unseen hairpin tracks; "
        f"hand-drawn {int(hand.finished.sum())} of {len(hand.finished)}"
    )


if __name__ == "__main__":
    main()
