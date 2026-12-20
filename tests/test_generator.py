import numpy as np
import pytest

from sim.generator import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    WINDOW,
    centripetal_loop,
    generate_track,
    held_out_difficulty,
    held_out_tracks,
    track_from_seed,
    training_seed,
)
from sim.race import Race, Status
from tests.driving import follow_centerline, run


def test_same_seed_gives_the_same_track():
    a, b = track_from_seed(123, 0.6), track_from_seed(123, 0.6)
    np.testing.assert_array_equal(a.control_points, b.control_points)
    assert a.width == b.width


def test_different_seeds_give_different_tracks():
    assert not np.array_equal(track_from_seed(1, 0.5).control_points, track_from_seed(2, 0.5).control_points)


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_generated_tracks_are_clean_loops_inside_the_window(difficulty):
    rng = np.random.default_rng(9)
    for _ in range(8):
        track = generate_track(rng, difficulty)
        left, right = track.walls
        points = np.vstack([left, right])
        assert track.closed and not track.self_intersects()
        assert points.min() >= 0 and points[:, 0].max() <= WINDOW[0] and points[:, 1].max() <= WINDOW[1]


def test_harder_tracks_bend_more():
    from render import curvature

    easy = np.mean([np.abs(curvature(track_from_seed(s, 0.0))).mean() for s in range(10)])
    hard = np.mean([np.abs(curvature(track_from_seed(s, 1.0))).mean() for s in range(10)])
    assert hard > 1.3 * easy


def test_road_width_varies_independently_of_difficulty():
    widths = [track_from_seed(s, d).width for s in range(20) for d in (0.0, 1.0)]
    assert min(widths) >= 50 and max(widths) <= 85 and max(widths) - min(widths) > 25


def test_held_out_sets_are_fixed_disjoint_and_span_difficulty():
    assert len(TEST_SEEDS) == 50 and len(VALIDATION_SEEDS) == 20
    assert not set(TEST_SEEDS) & set(VALIDATION_SEEDS)
    assert held_out_difficulty(0, 50) == pytest.approx(0.3) and held_out_difficulty(49, 50) == pytest.approx(1.0)
    first, second = held_out_tracks(TEST_SEEDS[:3]), held_out_tracks(TEST_SEEDS[:3])
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.control_points, b.control_points)


def test_training_seeds_never_touch_held_out_seeds():
    rng = np.random.default_rng(0)
    seeds = {training_seed(rng) for _ in range(5000)}
    assert not seeds & set(TEST_SEEDS) and not seeds & set(VALIDATION_SEEDS)


def test_every_held_out_track_can_be_driven():
    for track in held_out_tracks(TEST_SEEDS[::7]):
        race = Race(track, stall_seconds=None, time_limit=120.0)
        assert run(race, lambda r: follow_centerline(r, cruise=90.0)) is Status.FINISHED


def test_centripetal_loop_passes_through_its_points():
    square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    curve = centripetal_loop(square, samples=8)
    for point in square:
        assert np.min(np.linalg.norm(curve - point, axis=1)) < 1e-9


def test_hairpin_tracks_are_clean_narrow_and_seeded():
    from sim.generator import HAIRPIN_TEST_SEEDS, HELD_OUT
    from render import curvature

    rng = np.random.default_rng(4)
    tracks = [generate_track(rng, 1.0, "hairpin") for _ in range(4)]
    for track in tracks:
        assert track.closed and not track.self_intersects()
        assert 26 <= track.width <= 62
        assert 1.0 / np.abs(curvature(track)).max() < 40
    a, b = track_from_seed(HAIRPIN_TEST_SEEDS[0], 0.5, "hairpin"), track_from_seed(HAIRPIN_TEST_SEEDS[0], 0.5, "hairpin")
    np.testing.assert_array_equal(a.control_points, b.control_points)
    assert set(HAIRPIN_TEST_SEEDS) <= HELD_OUT


def test_hairpin_held_out_tracks_can_be_driven_slowly():
    from sim.generator import HAIRPIN_TEST_SEEDS

    for track in held_out_tracks(HAIRPIN_TEST_SEEDS[::6], "hairpin"):
        finished = False
        for cruise in (50.0, 65.0):
            race = Race(track, stall_seconds=None, time_limit=300.0)
            finished |= run(race, lambda r: follow_centerline(r, lookahead=3, cruise=cruise)) is Status.FINISHED
        assert finished
