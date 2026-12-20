import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from editor import Editor
from sim.track import Track


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    yield
    pygame.quit()


def click(editor: Editor, pos, button: int = 1) -> None:
    editor.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button))
    editor.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=button))


def key(editor: Editor, k: int) -> None:
    editor.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k))


def test_draw_loop_save_and_reload(tmp_path):
    path = tmp_path / "loop.json"
    editor = Editor(path)
    for pos in [(300, 200), (800, 200), (900, 450), (550, 600), (200, 450)]:
        click(editor, pos)
    key(editor, pygame.K_c)
    editor.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=2))
    key(editor, pygame.K_s)

    saved = Track.load(path)
    assert saved.closed and saved.width == 80.0 and len(saved.control_points) == 5
    assert not saved.self_intersects()

    reopened = Editor(path)
    assert reopened.points == editor.points and reopened.closed


def test_drag_delete_and_undo(tmp_path):
    editor = Editor(tmp_path / "t.json")
    for pos in [(100, 100), (400, 100), (700, 100)]:
        click(editor, pos)
    editor.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(400, 100), button=1))
    editor.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(400, 300), rel=(0, 200), buttons=(1, 0, 0)))
    editor.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(400, 300), button=1))
    assert editor.points[1] == (400.0, 300.0)
    click(editor, (100, 100), button=3)
    assert len(editor.points) == 2
    key(editor, pygame.K_z)
    assert len(editor.points) == 1 and editor.track is None


def test_save_refuses_too_few_points(tmp_path):
    path = tmp_path / "t.json"
    editor = Editor(path)
    click(editor, (100, 100))
    key(editor, pygame.K_s)
    assert not path.exists()


def test_bad_file_does_not_crash(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    editor = Editor(path)
    assert editor.points == [] and "Could not load" in editor.message


def test_draw_renders_without_error(tmp_path):
    editor = Editor(tmp_path / "t.json")
    for pos in [(200, 200), (600, 250), (900, 500)]:
        click(editor, pos)
    surface = pygame.Surface(editor.size)
    editor.draw(surface, pygame.font.SysFont(None, 16))
    assert surface.get_at((600, 250))[:3] != (34, 70, 40)


def test_track_layer_is_reused_until_the_track_changes(tmp_path):
    editor = Editor(tmp_path / "t.json")
    for pos in [(200, 200), (600, 250), (900, 500)]:
        click(editor, pos)
    layer = editor.painter.track_layer(editor.track, show_gates=True)
    assert editor.painter.track_layer(editor.track, show_gates=True) is layer
    click(editor, (300, 600))
    assert editor.painter.track_layer(editor.track, show_gates=True) is not layer
