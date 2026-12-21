"""Score networks on a fixed set of tracks with the same rules for everyone.

Each track gets its own time limit from its length, so a long track isn't
unfairly cut short. Results per genome: finish rate, mean course progress,
crash rate (runs that ended in a wall rather than a timeout) and mean lap
time over the tracks it finished.
"""

from dataclasses import dataclass

import numpy as np

from evo.ga import GAConfig, simulate
from evo.network import Network
from sim.fleet import CRASHED, FINISHED
from sim.sensors import Sensors
from sim.track import Track

MIN_TIME_LIMIT = 15.0
PX_PER_SECOND_ALLOWED = 45.0


def time_limit_for(track: Track) -> float:
    return max(MIN_TIME_LIMIT, track.length / PX_PER_SECOND_ALLOWED)


@dataclass
class Scores:
    finished: np.ndarray
    progress: np.ndarray
    crashed: np.ndarray
    lap_time: np.ndarray

    @property
    def finish_rate(self) -> np.ndarray:
        return self.finished.mean(axis=0)

    @property
    def mean_progress(self) -> np.ndarray:
        return self.progress.mean(axis=0)

    @property
    def crash_rate(self) -> np.ndarray:
        return self.crashed.mean(axis=0)

    @property
    def mean_lap_time(self) -> np.ndarray:
        total = np.where(self.finished, self.lap_time, 0.0).sum(axis=0)
        count = self.finished.sum(axis=0)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def run_track(network: Network, genomes: np.ndarray, track: Track, sensors: Sensors) -> tuple[np.ndarray, ...]:
    config = GAConfig(time_limit=time_limit_for(track), stall_seconds=3.0)
    fleet = simulate(network, genomes, track, sensors, config)
    return fleet.status == FINISHED, fleet.progress(), fleet.status == CRASHED, fleet.end_times()


def benchmark(network: Network, genomes: np.ndarray, tracks: list[Track], sensors: Sensors | None = None, pool=None) -> Scores:
    """Rows are tracks, columns are genomes."""
    sensors = sensors or Sensors()
    genomes = np.atleast_2d(genomes)
    jobs = [(network, genomes, t, sensors) for t in tracks]
    results = pool.starmap(run_track, jobs) if pool is not None else [run_track(*job) for job in jobs]
    finished, progress, crashed, laps = (np.array(part) for part in zip(*results))
    return Scores(finished, progress, crashed, laps)


def main() -> None:
    import argparse
    from multiprocessing import Pool
    from pathlib import Path

    from evo.network import load_genome
    from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks
    from sim.track import Track

    parser = argparse.ArgumentParser(description="Score a saved network on the 50 held-out tracks")
    parser.add_argument("genomes", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    loops = held_out_tracks(TEST_SEEDS)
    hairpins = held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")
    hand = [Track.load(Path(p)) for p in ("tracks/grand_prix.json", "tracks/sample_loop.json", "tracks/hand_drawn.json")]
    hand += [Track(t.control_points[::-1].copy(), t.width, t.closed) for t in hand]
    with Pool(args.workers) as pool:
        for path in args.genomes:
            network, genome = load_genome(path)
            scores = benchmark(network, genome, loops, pool=pool)
            bands = np.array_split(scores.finished[:, 0], 3)
            pins = benchmark(network, genome, hairpins, pool=pool)
            drawn = benchmark(network, genome, hand, pool=pool)
            print(
                f"{path}: finished {scores.finish_rate[0]:.0%} of {len(loops)} unseen loop tracks "
                f"(easy {bands[0].mean():.0%}, medium {bands[1].mean():.0%}, hard {bands[2].mean():.0%}), "
                f"progress {scores.mean_progress[0]:.0%}, crashed {scores.crash_rate[0]:.0%}, "
                f"mean lap {scores.mean_lap_time[0]:.1f} s; "
                f"{pins.finish_rate[0]:.0%} of {len(hairpins)} unseen hairpin tracks; "
                f"hand-drawn {int(drawn.finished.sum())} of {len(hand)} "
                f"(Grand Prix, sample loop, the hand-drawn track, then each reversed: {drawn.finished[:, 0].astype(int).tolist()})"
            )


if __name__ == "__main__":
    main()
