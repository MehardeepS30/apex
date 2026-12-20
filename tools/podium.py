"""The podium: every driver on the same held-out tracks, with the same rules.

    python -m tools.podium            writes results/podium.csv and results/podium.md

Tracks: the 50 unseen loop test tracks, the 20 unseen hairpin test tracks, and 8 hand-drawn drives
(four hand-drawn tracks, each in both directions, built exactly as rl/benchmark.py builds them).
None of these tracks was used for training or for choosing a checkpoint.
"""

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

DRIVERS = {
    "stage3": ("Stage 3 car", "10 numbers (9 sensors + speed)", "genetic algorithm", "models/any_track_hairpins_h16.npz"),
    "ppo_sensors": ("PPO sensor car", "10 numbers (9 sensors + speed)", "PPO", "models/ppo_sensors.zip"),
    "ppo_pixels": ("PPO camera car", "84x84 camera, 4 frames", "PPO", "models/ppo_pixels.zip"),
}
SETS = {"loops": "unseen loops", "hairpins": "unseen hairpins", "hand": "hand-drawn drives"}


def tracks_for(name: str):
    from rl.benchmark import HAND_DRAWN
    from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks
    from sim.track import Track

    if name == "loops":
        return held_out_tracks(TEST_SEEDS)
    if name == "hairpins":
        return held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")
    hand = [Track.load(ROOT / p) for p in HAND_DRAWN]
    return hand + [Track(t.control_points[::-1].copy(), t.width, t.closed) for t in hand]


def score(job: tuple[str, str]) -> dict:
    driver, set_name = job
    tracks = tracks_for(set_name)
    model = ROOT / DRIVERS[driver][3]
    if driver == "stage3":
        from evaluation.benchmark import benchmark
        from evo.network import load_genome

        network, genome = load_genome(model)
        scores = benchmark(network, genome[None, :], tracks)
    else:
        from rl.agent import PPOAgent, benchmark_agent
        from rl.benchmark import detect_mode

        scores = benchmark_agent(PPOAgent(model, detect_mode(model), device="cpu"), tracks)
    finished = int(scores.finished[:, 0].sum())
    lap = float(scores.mean_lap_time[0])
    return {
        "driver": driver,
        "set": set_name,
        "finished": finished,
        "total": len(tracks),
        "finish_rate": round(finished / len(tracks), 4),
        "crash_rate": round(float(scores.crash_rate[0]), 4),
        "mean_progress": round(float(scores.mean_progress[0]), 4),
        "mean_lap_s": None if np.isnan(lap) else round(lap, 2),
    }


def write_markdown(rows: list[dict], out: Path) -> None:
    by = {(r["driver"], r["set"]): r for r in rows}

    def total(driver):
        return sum(by[(driver, s)]["finished"] for s in SETS) / sum(by[(driver, s)]["total"] for s in SETS)

    order = sorted(DRIVERS, key=total, reverse=True)
    medals = ["🥇", "🥈", "🥉"]
    lines = [
        "| | driver | sees | trained with | unseen loops | unseen hairpins | hand-drawn drives | all 78 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for place, d in enumerate(order):
        label, sees, how, _ = DRIVERS[d]
        cells = [f"{by[(d, s)]['finished']}/{by[(d, s)]['total']}" for s in SETS]
        lines.append(f"| {medals[place]} | **{label}** | {sees} | {how} | {' | '.join(cells)} | **{total(d):.0%}** |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the medals in podium.md on a Windows console
    RESULTS.mkdir(exist_ok=True)
    jobs = [(d, s) for d in DRIVERS for s in SETS]
    with Pool(min(6, len(jobs))) as pool:
        rows = pool.map(score, jobs)
    with (RESULTS / "podium.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, RESULTS / "podium.md")
    for r in rows:
        print(f"{r['driver']:12s} {r['set']:9s} {r['finished']:3d}/{r['total']:<3d} crash {r['crash_rate']:.0%}  lap {r['mean_lap_s']}")
    print((RESULTS / "podium.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
