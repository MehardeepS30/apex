import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from drive import DriveApp, controls_from_keys
from sim.race import Status
from sim.track import Track


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    yield
    pygame.quit()


class Keys:
    def __init__(self, *down: int) -> None:
        self.down = set(down)

    def __getitem__(self, key: int) -> bool:
        return key in self.down


def straight_app() -> DriveApp:
    return DriveApp(Track(np.array([[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]]), width=60.0))


def test_keys_map_to_controls():
    assert controls_from_keys(Keys()) == (0.0, 0.0)
    assert controls_from_keys(Keys(pygame.K_UP, pygame.K_RIGHT)) == (1.0, 1.0)
    assert controls_from_keys(Keys(pygame.K_s, pygame.K_a)) == (-1.0, -1.0)
    assert controls_from_keys(Keys(pygame.K_UP, pygame.K_DOWN)) == (0.0, 0.0)


def test_finishing_records_best_time_and_r_restarts():
    app = straight_app()
    while not app.race.done:
        app.update(1.0, 0.0)
    assert app.race.status is Status.FINISHED and app.best_time == pytest.approx(app.race.elapsed)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
    assert app.race.status is Status.DRIVING and app.race.steps == 0


def test_escape_quits():
    app = straight_app()
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert not app.running


def test_draw_renders_the_car(tmp_path):
    app = straight_app()
    surface = pygame.Surface(app.size)
    app.draw(surface, pygame.font.SysFont(None, 16))
    x, y = app.race.car.position.astype(int)
    r, g, b = surface.get_at((x - 4, y - 3))[:3]
    assert b > 150 and b > r + 60


def test_v_toggles_the_sensor_rays():
    app = straight_app()
    assert app.show_sensors
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v))
    assert not app.show_sensors


def test_sensor_rays_are_drawn_when_shown():
    app = straight_app()
    font = pygame.font.SysFont(None, 16)
    on, off = pygame.Surface(app.size), pygame.Surface(app.size)
    app.draw(on, font)
    app.show_sensors = False
    app.draw(off, font)
    x, y = app.race.car.position.astype(int)
    assert on.get_at((x, y - 25)) != off.get_at((x, y - 25))
