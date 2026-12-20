import numpy as np
import pytest

from sim.geometry import segments_intersect
from sim.track import CHECKPOINT_SPACING, Track


def circle(n: int = 12, radius: float = 250.0, center=(500.0, 350.0)) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)])


def test_straight_track_walls_are_width_apart():
    track = Track(np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]]), width=60.0)
    left, right = track.walls
    np.testing.assert_allclose(np.linalg.norm(left - right, axis=1), 60.0, atol=1e-6)


def test_straight_track_length_matches_control_points():
    track = Track(np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]]), width=60.0)
    assert track.length == pytest.approx(600.0, rel=0.01)


def test_checkpoints_are_evenly_spaced_and_span_the_road():
    track = Track(np.array([[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]]), width=60.0)
    gates = track.checkpoints()
    mids = (gates[:, :2] + gates[:, 2:]) / 2
    spacing = np.linalg.norm(np.diff(mids, axis=0), axis=1)
    assert spacing.mean() == pytest.approx(CHECKPOINT_SPACING, rel=0.1)
    np.testing.assert_allclose(np.linalg.norm(gates[:, :2] - gates[:, 2:], axis=1), 60.0, atol=1e-6)


def test_open_track_has_start_cap():
    track = Track(np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]]), width=60.0)
    left, right = track.walls
    cap = track.wall_segments()[-1]
    np.testing.assert_allclose(cap, np.concatenate([left[0], right[0]]))


def test_closed_circle_is_valid_and_does_not_self_intersect():
    track = Track(circle(), width=70.0, closed=True)
    assert track.is_valid
    assert not track.self_intersects()
    assert track.length == pytest.approx(2 * np.pi * 250.0, rel=0.03)


def test_figure_eight_self_intersects():
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    pts = np.column_stack([500 + 300 * np.sin(t), 350 + 150 * np.sin(2 * t)])
    assert Track(pts, width=50.0, closed=True).self_intersects()


def test_too_tight_hairpin_self_intersects():
    pts = np.array([[100.0, 300.0], [400.0, 300.0], [420.0, 320.0], [400.0, 340.0], [100.0, 340.0]])
    assert Track(pts, width=80.0).self_intersects()


def test_start_pose_points_along_the_track():
    track = Track(np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]]), width=60.0)
    position, heading = track.start_pose()
    assert position[0] == pytest.approx(116.0, abs=10.0)
    assert heading == pytest.approx(0.0, abs=1e-6)


def test_save_and_load_round_trip(tmp_path):
    track = Track(circle(), width=65.0, closed=True)
    path = tmp_path / "loop.json"
    track.save(path)
    loaded = Track.load(path)
    assert loaded.closed and loaded.width == 65.0
    np.testing.assert_allclose(loaded.control_points, track.control_points, atol=0.01)


def test_validity_needs_enough_points():
    assert not Track(np.array([[0.0, 0.0]])).is_valid
    assert Track(np.array([[0.0, 0.0], [100.0, 0.0]])).is_valid
    assert not Track(np.array([[0.0, 0.0], [100.0, 0.0]]), closed=True).is_valid


def test_width_must_be_positive():
    with pytest.raises(ValueError):
        Track(np.array([[0.0, 0.0], [100.0, 0.0]]), width=0.0)


def test_segments_intersect_cross_and_parallel():
    a = np.array([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 0.0]])
    b = np.array([[0.0, 10.0, 10.0, 0.0], [0.0, -5.0, 10.0, -5.0]])
    np.testing.assert_array_equal(segments_intersect(a, b), [[True, False], [True, False]])
