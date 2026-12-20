"""Draw the line a network drives on several tracks, as one image.

    python -m evaluation.trace models/random_h16.npz --out docs/unseen_tracks.png

Each panel is one held-out track the network never trained on. The path is
green where it finished and red where it crashed or ran out of time.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from evaluation.benchmark import time_limit_for
from evo.network import Network, load_genome
from sim.race import Race, Status
from sim.sensors import Sensors, observe
from sim.track import Track

PATH_DONE = (90, 230, 120)
PATH_FAILED = (255, 80, 60)


def drive_path(network: Network, genome: np.ndarray, track: Track) -> tuple[np.ndarray, Race]:
    race = Race(track, stall_seconds=3.0, time_limit=time_limit_for(track))
    sensors, walls = Sensors(), track.wall_segments()
    path = [race.car.position.copy()]
    while not race.done:
        throttle, steer = network.forward(genome[None, :], observe(race.car, walls, sensors)[None, :])[0]
        race.step(throttle, steer)
        path.append(race.car.position.copy())
    return np.array(path), race


def trace_sheet(network: Network, genome: np.ndarray, tracks: list[Track], labels: list[str], out: Path, columns: int = 3) -> list[Race]:
    import pygame

    from render import CAR, CAR_CRASHED, CAR_FINISHED, Painter

    size = (1100, 750)
    painter = Painter(size)
    font = pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 30)
    cell = (size[0] // columns, size[1] // columns)
    rows = -(-len(tracks) // columns)
    sheet = pygame.Surface((cell[0] * columns + columns - 1, cell[1] * rows + rows - 1))
    sheet.fill((20, 22, 28))
    races = []
    for n, (track, label) in enumerate(zip(tracks, labels)):
        path, race = drive_path(network, genome, track)
        races.append(race)
        surface = pygame.Surface(size)
        painter.draw_track(surface, track)
        done = race.status is Status.FINISHED
        pygame.draw.lines(surface, PATH_DONE if done else PATH_FAILED, False, path, 4)
        color = {Status.FINISHED: CAR_FINISHED, Status.CRASHED: CAR_CRASHED}.get(race.status, CAR)
        painter.draw_car(surface, race.car, color)
        result = f"finished in {race.elapsed:.1f} s" if done else f"{race.status.value} at {race.progress:.0%}"
        text = font.render(f"{label}: {result}", True, (240, 240, 240))
        pygame.draw.rect(surface, (16, 18, 24), (0, 0, text.get_width() + 30, text.get_height() + 20))
        surface.blit(text, (15, 10))
        x, y = (n % columns) * (cell[0] + 1), (n // columns) * (cell[1] + 1)
        sheet.blit(pygame.transform.smoothscale(surface, cell), (x, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(sheet, str(out))
    return races


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a network's driving line on held-out tracks")
    parser.add_argument("genome", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/unseen_tracks.png"))
    parser.add_argument("--indices", type=int, nargs="+", default=[2, 12, 22, 32, 42, 49], help="which of the 50 test tracks")
    args = parser.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    from sim.generator import TEST_SEEDS, held_out_difficulty, track_from_seed

    pygame.init()
    network, genome = load_genome(args.genome)
    tracks = [track_from_seed(TEST_SEEDS[i], held_out_difficulty(i, len(TEST_SEEDS))) for i in args.indices]
    labels = [f"test track {i + 1}, difficulty {held_out_difficulty(i, len(TEST_SEEDS)):.1f}" for i in args.indices]
    races = trace_sheet(network, genome, tracks, labels, args.out)
    print(f"Saved {args.out}: finished {sum(r.status is Status.FINISHED for r in races)} of {len(races)}")
    pygame.quit()


if __name__ == "__main__":
    main()
