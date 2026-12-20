import numpy as np
import pytest

from sim.car import CarParams
from sim.fleet import CRASHED, DRIVING, FINISHED, STALLED, Fleet
from sim.geometry import segments_intersect
from sim.grid import WallGrid, point_segment_distance
from sim.race import Race, Status
from sim.sensors import Sensors
from sim.track import Track
from tests.driving import follow_centerline

CODES = {Status.DRIVING: DRIVING, Status.CRASHED: CRASHED, Status.FINISHED: FINISHED, Status.STALLED: STALLED}


def grand_prix() -> Track:
    return Track.load("tracks/grand_prix.json")


def test_fleet_matches_single_car_races_step_for_step():
    track = grand_prix()
    controls = [lambda r: follow_centerline(r), lambda r: (1.0, 0.3), lambda r: (0.6, -0.2), lambda r: (0.0, 0.0)]
    races = [Race(track, stall_seconds=3.0, time_limit=40.0) for _ in controls]
    fleet = Fleet(track, len(controls), stall_seconds=3.0, time_limit=40.0)
    while not fleet.done:
        actions = np.array([c(r) if not r.done else (0.0, 0.0) for c, r in zip(controls, races)])
        for race, (throttle, steer) in zip(races, actions):
            race.step(throttle, steer)
        fleet.step(actions[:, 0], actions[:, 1])
        for i, race in enumerate(races):
            np.testing.assert_allclose(fleet.positions[i], race.car.position, atol=1e-9)
            assert fleet.status[i] == CODES[race.status]
            assert fleet.gates_passed[i] == race.gates_passed
    assert fleet.status[0] == FINISHED


def test_finished_and_crashed_cars_stop_moving():
    fleet = Fleet(grand_prix(), 2)
    while not fleet.done:
        fleet.step(np.array([1.0, 1.0]), np.array([1.0, -1.0]))
    frozen = fleet.positions.copy()
    fleet.step(np.array([1.0, 1.0]), np.array([0.0, 0.0]))
    np.testing.assert_array_equal(fleet.positions, frozen)


def test_progress_grows_between_gates():
    track = Track(np.array([[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]]), width=70.0)
    fleet = Fleet(track, 1, stall_seconds=None, time_limit=None)
    start = fleet.progress()[0]
    for _ in range(5):
        fleet.step(np.array([1.0]), np.array([0.0]))
    assert fleet.gates_passed[0] == 0 and fleet.progress()[0] > start


def test_wall_grid_returns_every_wall_within_reach():
    track = grand_prix()
    walls = track.wall_segments()
    grid = WallGrid(walls, radius=60.0)
    rng = np.random.default_rng(1)
    points = rng.uniform([100, 90], [1040, 740], (300, 2))
    near = point_segment_distance(points, walls) <= 60.0
    gathered = grid.gather(points)
    for i in range(len(points)):
        expected = {tuple(w) for w in walls[near[i]]}
        assert expected <= {tuple(w) for w in gathered[i]}


def test_grid_sensors_match_brute_force():
    track = grand_prix()
    sensors = Sensors()
    rng = np.random.default_rng(2)
    centre = track.centerline[rng.integers(0, len(track.centerline), 50)]
    positions = centre + rng.uniform(-20, 20, (50, 2))
    headings = rng.uniform(-np.pi, np.pi, 50)
    brute = sensors.distances_many(positions, headings, track.wall_segments())
    gridded = sensors.distances_many(positions, headings, track.wall_grid(sensors.max_range).gather(positions))
    np.testing.assert_allclose(gridded, brute)


def test_batched_segment_intersection_matches_one_at_a_time():
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 10, (5, 3, 4))
    b = rng.uniform(0, 10, (5, 7, 4))
    batched = segments_intersect(a, b)
    for n in range(5):
        np.testing.assert_array_equal(batched[n], segments_intersect(a[n], b[n]))


def test_too_fast_a_fleet_is_rejected():
    with pytest.raises(ValueError):
        Fleet(grand_prix(), 3, params=CarParams(max_speed=900.0))
