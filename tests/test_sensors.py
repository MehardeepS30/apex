import numpy as np
import pytest

from sim.car import Car
from sim.race import Race, Status
from sim.sensors import Sensors, observe
from sim.track import Track
from tests.driving import follow_by_sensors, run

WALL_AHEAD = np.array([[100.0, -500.0, 100.0, 500.0]])


def straight_track() -> Track:
    return Track(np.array([[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]]), width=70.0)


def test_forward_ray_measures_distance_to_a_wall_ahead():
    sensors = Sensors(angles=np.array([0.0]), max_range=200.0)
    car = Car([0.0, 0.0], 0.0)
    assert sensors.distances(car, WALL_AHEAD)[0] == pytest.approx(100.0)
    assert sensors.read(car, WALL_AHEAD)[0] == pytest.approx(0.5)


def test_angled_ray_travels_further_to_the_same_wall():
    sensors = Sensors(angles=np.radians([30.0, -30.0]), max_range=200.0)
    distances = sensors.distances(Car([0.0, 0.0], 0.0), WALL_AHEAD)
    np.testing.assert_allclose(distances, 100.0 / np.cos(np.radians(30.0)))


def test_wall_out_of_range_reads_one():
    sensors = Sensors(angles=np.array([0.0]), max_range=50.0)
    assert sensors.read(Car([0.0, 0.0], 0.0), WALL_AHEAD)[0] == 1.0


def test_wall_behind_is_not_seen():
    sensors = Sensors(angles=np.array([0.0]), max_range=200.0)
    assert sensors.read(Car([0.0, 0.0], np.pi), WALL_AHEAD)[0] == 1.0


def test_nearest_of_several_walls_wins():
    walls = np.vstack([WALL_AHEAD, [[40.0, -10.0, 40.0, 10.0]], [[150.0, -10.0, 150.0, 10.0]]])
    sensors = Sensors(angles=np.array([0.0]), max_range=200.0)
    assert sensors.distances(Car([0.0, 0.0], 0.0), walls)[0] == pytest.approx(40.0)


def test_rays_turn_with_the_car():
    sensors = Sensors(angles=np.array([0.0]), max_range=200.0)
    car = Car([0.0, 0.0], np.pi / 2)
    wall_below = np.array([[-50.0, 80.0, 50.0, 80.0]])
    assert sensors.distances(car, wall_below)[0] == pytest.approx(80.0)


def test_side_rays_read_half_the_road_width_when_centred():
    track = straight_track()
    position, heading = track.start_pose()
    sensors = Sensors()
    distances = sensors.distances(Car(position, heading), track.wall_segments())
    assert distances[0] == pytest.approx(35.0, abs=0.5)
    assert distances[-1] == pytest.approx(35.0, abs=0.5)
    assert distances[sensors.count // 2] == sensors.max_range


def test_closer_wall_reads_lower_on_that_side():
    track = straight_track()
    position, heading = track.start_pose()
    readings = Sensors().read(Car(position + [0.0, -20.0], heading), track.wall_segments())
    assert readings[0] < readings[-1]


def test_hit_points_end_on_the_wall_or_at_full_range():
    sensors = Sensors(angles=np.array([0.0, np.pi / 2]), max_range=200.0)
    ends = sensors.hit_points(Car([0.0, 0.0], 0.0), WALL_AHEAD)
    np.testing.assert_allclose(ends, [[100.0, 0.0], [0.0, 200.0]], atol=1e-9)


def test_observation_is_readings_then_speed():
    track = straight_track()
    position, heading = track.start_pose()
    car = Car(position, heading, speed=130.0)
    sensors = Sensors()
    obs = observe(car, track.wall_segments(), sensors)
    assert obs.shape == (sensors.count + 1,) and obs.dtype == np.float32
    assert obs[-1] == pytest.approx(130.0 / car.params.max_speed)
    assert np.all((obs[:-1] >= 0.0) & (obs[:-1] <= 1.0))


@pytest.mark.parametrize("name", ["sample_loop", "grand_prix"])
def test_a_driver_using_only_the_sensors_can_lap_the_tracks(name):
    sensors = Sensors()
    race = Race(Track.load(f"tracks/{name}.json"))
    assert run(race, lambda r: follow_by_sensors(r, sensors)) is Status.FINISHED
