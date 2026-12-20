"""Draw, edit, save and load tracks.

Controls:
    Left click        add a point, or drag an existing one
    Right click       delete the point under the mouse
    Mouse wheel       change the road width
    C                 toggle a closed loop / open track
    Z                 undo the last point
    N                 clear everything
    S / L             save / load the track file
    Esc               quit
"""

import argparse
from pathlib import Path

import numpy as np
import pygame

from render import Painter, draw_panel
from sim.track import Track

WINDOW_SIZE = (1100, 750)
PICK_RADIUS = 12
MIN_WIDTH, MAX_WIDTH, WIDTH_STEP = 30.0, 160.0, 5.0

POINT = (250, 200, 60)
POINT_HOT = (255, 255, 255)
POINT_RIM = (20, 20, 24)


class Editor:
    def __init__(self, path: Path, size: tuple[int, int] = WINDOW_SIZE) -> None:
        self.path = path
        self.size = size
        self.points: list[tuple[float, float]] = []
        self.width = 70.0
        self.closed = False
        self.dragging: int | None = None
        self.message = f"Editing {path}"
        self.running = True
        self.track: Track | None = None
        self.intersects = False
        self.painter = Painter(size)
        if path.exists():
            self.load()

    def rebuild(self) -> None:
        candidate = Track(np.array(self.points), self.width, self.closed) if self.points else None
        self.track = candidate if candidate is not None and candidate.is_valid else None
        self.intersects = self.track is not None and self.track.self_intersects()

    def point_at(self, pos: tuple[int, int]) -> int | None:
        if not self.points:
            return None
        dist = np.linalg.norm(np.array(self.points) - np.array(pos), axis=1)
        idx = int(np.argmin(dist))
        return idx if dist[idx] <= PICK_RADIUS else None

    def save(self) -> None:
        if self.track is None:
            self.message = "Need at least 2 points (3 for a loop) to save"
            return
        self.track.save(self.path)
        warning = "  (warning: walls cross)" if self.intersects else ""
        self.message = f"Saved {self.path}{warning}"

    def load(self) -> None:
        try:
            track = Track.load(self.path)
        except (OSError, ValueError, KeyError) as error:
            self.message = f"Could not load {self.path}: {error}"
            return
        self.points = [tuple(p) for p in track.control_points]
        self.width, self.closed = track.width, track.closed
        self.rebuild()
        self.message = f"Loaded {self.path}"

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit = self.point_at(event.pos)
            if hit is None:
                self.points.append((float(event.pos[0]), float(event.pos[1])))
                self.dragging = len(self.points) - 1
                self.rebuild()
            else:
                self.dragging = hit
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            hit = self.point_at(event.pos)
            if hit is not None:
                del self.points[hit]
                self.rebuild()
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = None
        elif event.type == pygame.MOUSEMOTION and self.dragging is not None:
            self.points[self.dragging] = (float(event.pos[0]), float(event.pos[1]))
            self.rebuild()
        elif event.type == pygame.MOUSEWHEEL:
            self.width = float(np.clip(self.width + WIDTH_STEP * event.y, MIN_WIDTH, MAX_WIDTH))
            self.rebuild()
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event.key)

    def handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_c:
            self.closed = not self.closed
            self.rebuild()
        elif key == pygame.K_z and self.points:
            self.points.pop()
            self.rebuild()
        elif key == pygame.K_n:
            self.points.clear()
            self.rebuild()
            self.message = "Cleared"
        elif key == pygame.K_s:
            self.save()
        elif key == pygame.K_l:
            self.load()

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if self.track is None:
            self.painter.draw_background(surface)
        else:
            self.painter.draw_track(surface, self.track, warn=self.intersects, show_gates=True, show_start_arrow=True)
        hot = self.point_at(pygame.mouse.get_pos()) if pygame.mouse.get_focused() else None
        for i, (x, y) in enumerate(self.points):
            pygame.draw.circle(surface, POINT_RIM, (int(x), int(y)), 8)
            pygame.draw.circle(surface, POINT_HOT if i == hot else POINT, (int(x), int(y)), 6)
        self.draw_hud(surface, font)

    def draw_hud(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        kind = "loop" if self.closed else "open"
        length = f"{self.track.length:.0f} px" if self.track is not None else "-"
        lines = [
            f"points {len(self.points)}   width {self.width:.0f}   {kind}   length {length}",
            "click add/drag  right-click delete  wheel width  C loop  Z undo  N clear  S save  L load",
            self.message,
        ]
        warning = "Walls cross: widen the curve or narrow the road" if self.intersects else None
        draw_panel(surface, font, lines, accent=warning)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track editor")
    parser.add_argument("path", nargs="?", default="tracks/track.json", type=Path)
    args = parser.parse_args()

    pygame.init()
    editor = Editor(args.path)
    screen = pygame.display.set_mode(editor.size)
    pygame.display.set_caption("Track editor")
    font = pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 17)
    clock = pygame.time.Clock()
    while editor.running:
        for event in pygame.event.get():
            editor.handle_event(event)
        editor.draw(screen, font)
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
