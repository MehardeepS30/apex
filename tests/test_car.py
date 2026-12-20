import numpy as np
import pytest

from sim.car import DT, Car, CarParams


def drive(car: Car, throttle: float, steer: float, seconds: float) -> None:
    for _ in range(int(round(seconds / DT))):
        car.step(throttle, steer)


def test_full_gas_reaches_but_never_passes_max_speed():
    car = Car([0.0, 0.0], 0.0)
    drive(car, 1.0, 0.0, 5.0)
    assert car.speed == pytest.approx(car.params.max_speed)
    assert car.position[0] > 0 and car.position[1] == pytest.approx(0.0)


def test_coasting_slows_to_a_stop_without_reversing():
    car = Car([0.0, 0.0], 0.0, speed=100.0)
    drive(car, 0.0, 0.0, 3.0)
    assert car.speed == 0.0


def test_brake_stops_then_reverses_to_the_reverse_limit():
    car = Car([0.0, 0.0], 0.0, speed=200.0)
    car.step(-1.0, 0.0)
    assert 0.0 < car.speed < 200.0
    drive(car, -1.0, 0.0, 3.0)
    assert car.speed == pytest.approx(-car.params.max_reverse)


def test_gas_while_reversing_brakes_to_zero_first():
    car = Car([0.0, 0.0], 0.0, speed=-50.0)
    car.step(1.0, 0.0)
    assert -50.0 < car.speed <= 0.0


def test_steer_right_turns_clockwise_on_screen():
    car = Car([0.0, 0.0], 0.0, speed=150.0)
    drive(car, 0.0, 1.0, 0.2)
    assert car.heading > 0 and car.position[1] > 0


def test_steer_left_turns_the_other_way():
    car = Car([0.0, 0.0], 0.0, speed=150.0)
    drive(car, 0.0, -1.0, 0.2)
    assert car.heading < 0 and car.position[1] < 0


def test_stopped_car_cannot_turn_on_the_spot():
    car = Car([0.0, 0.0], 0.0)
    car.step(0.0, 1.0)
    assert car.heading == 0.0


def test_reversing_with_right_steer_swings_the_nose_left():
    car = Car([0.0, 0.0], 0.0, speed=-50.0)
    car.step(0.0, 1.0)
    assert car.heading < 0


def test_inputs_are_clipped():
    a, b = Car([0.0, 0.0], 0.0, speed=100.0), Car([0.0, 0.0], 0.0, speed=100.0)
    a.step(5.0, 5.0)
    b.step(1.0, 1.0)
    np.testing.assert_allclose(a.position, b.position)
    assert a.heading == b.heading and a.speed == b.speed


def test_heading_stays_wrapped():
    car = Car([0.0, 0.0], 0.0, speed=200.0)
    drive(car, 0.0, 1.0, 10.0)
    assert -np.pi <= car.heading < np.pi


def test_corners_match_car_size():
    car = Car([100.0, 50.0], np.pi / 3)
    pts = car.corners()
    assert np.linalg.norm(pts[0] - pts[1]) == pytest.approx(car.params.width)
    assert np.linalg.norm(pts[1] - pts[2]) == pytest.approx(car.params.length)
    np.testing.assert_allclose(pts.mean(axis=0), car.position)


def test_front_is_ahead_of_the_car():
    car = Car([0.0, 0.0], 0.0)
    pts = car.corners()
    assert pts[0][0] > 0 and pts[1][0] > 0 and pts[2][0] < 0
    assert pts[0][1] < 0 < pts[1][1]


def test_default_car_cannot_tunnel_through_a_wall_in_one_step():
    params = CarParams()
    assert params.max_step_distance() < params.width
