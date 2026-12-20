import numpy as np
import pytest

from evaluation.benchmark import Scores, benchmark, time_limit_for
from evo.network import Network
from evo.random_training import Curriculum
from sim.generator import held_out_tracks, TEST_SEEDS
from sim.track import Track


def test_time_limit_grows_with_track_length():
    short = Track(np.array([[100.0, 300.0], [300.0, 300.0]]), width=60.0)
    long = Track.load("tracks/grand_prix.json")
    assert time_limit_for(short) == 15.0 and time_limit_for(long) > 40.0


def test_scores_summarise_per_genome():
    finished = np.array([[True, False], [True, False], [False, False]])
    scores = Scores(
        finished=finished,
        progress=np.array([[1.0, 0.2], [1.0, 0.4], [0.5, 0.6]]),
        crashed=np.array([[False, True], [False, False], [True, True]]),
        lap_time=np.array([[10.0, 3.0], [14.0, 9.0], [5.0, 4.0]]),
    )
    np.testing.assert_allclose(scores.finish_rate, [2 / 3, 0.0])
    np.testing.assert_allclose(scores.mean_progress, [2.5 / 3, 0.4])
    np.testing.assert_allclose(scores.crash_rate, [1 / 3, 2 / 3])
    assert scores.mean_lap_time[0] == pytest.approx(12.0) and np.isnan(scores.mean_lap_time[1])


def test_benchmark_shape_and_a_parked_car_finishes_nothing():
    network = Network((10, 2))
    parked = np.zeros((2, network.genome_size))
    scores = benchmark(network, parked, held_out_tracks(TEST_SEEDS[:2]))
    assert scores.finished.shape == (2, 2)
    assert scores.finish_rate.max() == 0.0 and scores.crash_rate.max() == 0.0


def test_curriculum_raises_only_when_the_best_car_finishes_enough():
    curriculum = Curriculum(step=0.1, raise_when_finished=0.75)
    assert curriculum.next_level(0.3, 0.5) == 0.3
    assert curriculum.next_level(0.3, 0.75) == pytest.approx(0.4)
    assert curriculum.next_level(1.0, 1.0) == 1.0


def test_curriculum_mixes_easier_tracks_below_the_level():
    rng = np.random.default_rng(0)
    levels = Curriculum(spread=0.4).track_difficulties(0.8, 200, rng)
    assert levels.min() >= 0.4 - 1e-9 and levels.max() <= 0.8
    assert np.all(Curriculum().track_difficulties(0.0, 3, rng) == 0.0)
