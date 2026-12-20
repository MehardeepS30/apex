"""Drive a track yourself with the keyboard.

Controls:
    Up / W       gas
    Down / S     brake, then reverse
    Left / A     steer left
    Right / D    steer right
    V            show or hide the sensor rays
    R            restart
    Esc          quit
"""

import argparse
from pathlib import Path

import pygame

from render import CAR, CAR_CRASHED, CAR_FINISHED, Painter, draw_panel
from sim.race import Race, Status
from sim.sensors import Sensors
from sim.track import Track

WINDOW_SIZE = (1100, 750)
FPS = 60

CAR_COLORS = {
    Status.DRIVING: CAR,
    Status.CRASHED: CAR_CRASHED,
    Status.FINISHED: CAR_FINISHED,
    Status.STALLED: CAR_CRASHED,
}

STATUS_TEXT = {
    Status.DRIVING: "",
    Status.CRASHED: "Crashed into the wall. Press R to restart",
    Status.FINISHED: "Finished! Press R to go again",
    Status.STALLED: "Out of time. Press R to restart",
}


def controls_from_keys(pressed) -> tuple[float, float]:
    """Keyboard state to (throttle, steer), each in [-1, 1]."""
    gas = pressed[pygame.K_UP] or pressed[pygame.K_w]
    brake = pressed[pygame.K_DOWN] or pressed[pygame.K_s]
    left = pressed[pygame.K_LEFT] or pressed[pygame.K_a]
    right = pressed[pygame.K_RIGHT] or pressed[pygame.K_d]
    return float(gas) - float(brake), float(right) - float(left)


class DriveApp:
    def __init__(self, track: Track, size: tuple[int, int] = WINDOW_SIZE, hint: str = "arrows or WASD drive") -> None:
        self.size = size
        self.hint = hint
        self.race = Race(track, stall_seconds=None)
        self.painter = Painter(size)
        self.sensors = Sensors()
        self.show_sensors = True
        self.best_time: float | None = None
        self.running = True

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            self.race.reset()
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_v:
            self.show_sensors = not self.show_sensors

    def update(self, throttle: float, steer: float) -> None:
        was_done = self.race.done
        status = self.race.step(throttle, steer)
        if status is Status.FINISHED and not was_done:
            time = self.race.elapsed
            self.best_time = time if self.best_time is None else min(self.best_time, time)

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        race = self.race
        self.painter.draw_track(surface, race.track, next_gate=race.next_gate)
        if self.show_sensors:
            self.painter.draw_sensors(surface, race.car, race.track.wall_segments(), self.sensors)
        self.painter.draw_car(surface, race.car, CAR_COLORS[race.status])
        best = f"{self.best_time:.2f} s" if self.best_time is not None else "-"
        lines = [
            f"{race.car.speed:4.0f} px/s    lap {race.elapsed:6.2f} s    best {best}",
            f"checkpoints {race.gates_passed}/{race.total_gates}    {self.hint}    V sensors    R restart    Esc quit",
        ]
        draw_panel(surface, font, lines, progress=race.progress, accent=STATUS_TEXT[race.status] or None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive a track with the keyboard")
    parser.add_argument("path", nargs="?", default="tracks/grand_prix.json", type=Path)
    parser.add_argument("--seed", type=int, default=None, help="drive a random track from this seed instead")
    parser.add_argument("--difficulty", type=float, default=0.7, help="difficulty of the random track, 0 to 1")
    args = parser.parse_args()

    from sim.generator import track_from_seed

    track = track_from_seed(args.seed, args.difficulty) if args.seed is not None else Track.load(args.path)
    pygame.init()
    app = DriveApp(track)
    screen = pygame.display.set_mode(app.size)
    pygame.display.set_caption("Drive")
    font = pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 17)
    clock = pygame.time.Clock()
    while app.running:
        for event in pygame.event.get():
            app.handle_event(event)
        app.update(*controls_from_keys(pygame.key.get_pressed()))
        app.draw(screen, font)
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()
