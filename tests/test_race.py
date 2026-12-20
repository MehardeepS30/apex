import numpy as np
import pytest

from sim.car import CarParams
from sim.race import Race, Status
from sim.track import Track
from tests.driving import follow_centerline, run

STRAIGHT = np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]])


def circle(n: int = 12, radius: float = 250.0, center=(500.0, 350.0)) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)])


def test_new_race_starts_clean_and_inside_the_road():
    race = Race(Track(STRAIGHT, width=60.0))
    assert race.status is Status.DRIVING and race.gates_passed == 0 and race.next_gate == 1
    race.step(0.0, 0.0)
    assert race.status is Status.DRIVING


def test_full_gas_down_a_straight_finishes():
    race = Race(Track(STRAIGHT, width=60.0))
    assert run(race, lambda r: (1.0, 0.0)) is Status.FINISHED
    assert race.progress == 1.0 and race.gates_passed == race.total_gates
    assert 2.0 < race.elapsed < 4.0


def test_steering_into_the_wall_crashes_and_freezes_the_car():
    race = Race(Track(STRAIGHT, width=60.0))
    assert run(race, lambda r: (1.0, 1.0)) is Status.CRASHED
    position = race.car.position.copy()
    assert race.step(1.0, 0.0) is Status.CRASHED
    np.testing.assert_allclose(race.car.position, position)
    assert race.car.speed == 0.0


def test_reversing_into_the_start_cap_crashes():
    race = Race(Track(STRAIGHT, width=60.0))
    assert run(race, lambda r: (-1.0, 0.0)) is Status.CRASHED
    assert race.gates_passed == 0


def test_sitting_still_stalls_after_the_timeout():
    race = Race(Track(STRAIGHT, width=60.0), stall_seconds=2.0)
    assert run(race, lambda r: (0.0, 0.0)) is Status.STALLED
    assert race.elapsed == pytest.approx(2.0, abs=0.05)


def test_no_stall_timeout_when_disabled():
    race = Race(Track(STRAIGHT, width=60.0), stall_seconds=None)
    run(race, lambda r: (0.0, 0.0), max_steps=1000)
    assert race.status is Status.DRIVING


def test_time_limit_ends_the_run():
    race = Race(Track(circle(), width=70.0, closed=True), stall_seconds=None, time_limit=1.0)
    assert run(race, lambda r: (0.3, 0.0)) is not Status.FINISHED
    assert race.elapsed <= 1.0 + 1e-9


def test_reset_puts_the_car_back_at_the_start():
    race = Race(Track(STRAIGHT, width=60.0))
    run(race, lambda r: (1.0, 1.0))
    race.reset()
    position, heading = race.track.start_pose()
    np.testing.assert_allclose(race.car.position, position)
    assert race.status is Status.DRIVING and race.steps == 0 and race.car.speed == 0.0


def test_following_the_centerline_completes_a_loop():
    race = Race(Track(circle(), width=70.0, closed=True))
    assert run(race, follow_centerline) is Status.FINISHED
    assert race.next_gate is None and race.gates_passed == len(race.gates)


def test_following_the_centerline_completes_the_sample_track():
    race = Race(Track.load("tracks/sample_loop.json"))
    assert run(race, follow_centerline) is Status.FINISHED


def test_gates_only_count_in_order():
    race = Race(Track(circle(), width=70.0, closed=True))
    gate = race.gates[5]
    middle = (gate[:2] + gate[2:]) / 2
    along = np.array([-(gate[3] - gate[1]), gate[2] - gate[0]])
    along /= np.linalg.norm(along)
    race.car.position = middle - 3.0 * along
    race.car.heading = float(np.arctan2(along[1], along[0]))
    race.car.speed = 200.0
    race.step(1.0, 0.0)
    assert np.dot(race.car.position - middle, along) > 0
    assert race.gates_passed == 0 and race.next_gate == 1


def test_too_fast_a_car_is_rejected():
    with pytest.raises(ValueError):
        Race(Track(STRAIGHT, width=60.0), params=CarParams(max_speed=900.0))


def test_grand_prix_track_is_clean_and_drivable():
    track = Track.load("tracks/grand_prix.json")
    assert track.closed and not track.self_intersects()
    assert run(Race(track), follow_centerline) is Status.FINISHED
