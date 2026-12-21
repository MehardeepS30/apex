"""Watch a trained network drive a track, or record it as a GIF.

    python play.py runs/grand_prix_h16_s0/best.npz tracks/grand_prix.json
    python play.py runs/grand_prix_h16_s0/best.npz tracks/grand_prix.json --gif docs/best.gif
    python play.py models/random_h16.npz --seed 42 --difficulty 0.8     a fresh random track
    python play.py tracks/my_track.json                                    the default car on a saved track

R restarts, V toggles the sensor rays, Esc quits.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from evo.network import Network, load_genome
from sim.sensors import Sensors, observe
from sim.track import Track

FPS = 60
DEFAULT_MODEL = Path("models/any_track_hairpins_h16.npz")
DEFAULT_TRACK = Path("tracks/grand_prix.json")


def network_controls(network: Network, genome: np.ndarray):
    def controls(app) -> tuple[float, float]:
        race = app.race
        obs = observe(race.car, race.track.wall_segments(), app.sensors)
        throttle, steer = network.forward(genome[None, :], obs[None, :])[0]
        return float(throttle), float(steer)

    return controls


def ppo_controls(path: Path, track: Track):
    """Controls from a trained PPO policy (.zip), deciding every 4 physics steps as in training."""
    from rl.agent import PPOAgent
    from rl.camera import Camera

    probe = PPOAgent(path, "sensors", device="cpu")
    mode = "pixels" if len(probe.model.observation_space.shape) == 3 else "sensors"
    agent = PPOAgent(path, mode, device="cpu") if mode == "pixels" else probe
    camera = Camera(track) if mode == "pixels" else None
    sensors = Sensors()
    state = {"action": np.zeros(2), "steps": 0, "race": None}

    def observation(race) -> np.ndarray:
        if camera is not None:
            return camera.image(race.car.position, race.car.heading)[:, :, None]
        return observe(race.car, race.track.wall_segments(), sensors)

    def controls(app) -> tuple[float, float]:
        race = app.race
        if state["race"] is not race or race.steps == 0:
            state["race"], state["steps"] = race, 0
            agent.reset(observation(race))
        if state["steps"] % 4 == 0:
            state["action"] = np.clip(agent.act(observation(race)), -1.0, 1.0)
        state["steps"] += 1
        return float(state["action"][0]), float(state["action"][1])

    return controls, mode


def record_gif(app, controls, path: Path, every: int = 3, scale: float = 0.5, max_seconds: float = 45.0) -> int:
    """Run headless and save every `every`-th frame to an animated GIF. Returns the frame count."""
    import pygame
    from PIL import Image

    font = pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 17)
    surface = pygame.Surface(app.size)
    size = (int(app.size[0] * scale), int(app.size[1] * scale))
    frames = []
    hold = 0
    while app.race.elapsed < max_seconds and hold < FPS:
        if app.race.done:
            hold += 1
        app.update(*controls(app))
        if app.race.steps % every == 0 or app.race.done:
            app.draw(surface, font)
            if len(frames) == 0 or not app.race.done or hold % every == 0:
                small = pygame.transform.smoothscale(surface, size)
                frames.append(Image.frombytes("RGB", size, pygame.image.tobytes(small, "RGB")))
    palette = frames[len(frames) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * every / FPS), loop=0, optimize=True, disposal=1)
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a trained network drive")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="a saved network (.npz) and/or a track (.json), in any order; defaults below",
    )
    parser.add_argument("--gif", type=Path, default=None, help="record to this GIF instead of opening a window")
    parser.add_argument("--seed", type=int, default=None, help="drive a random track from this seed instead")
    parser.add_argument("--difficulty", type=float, default=0.7, help="difficulty of the random track, 0 to 1")
    args = parser.parse_args()
    networks = [p for p in args.paths if p.suffix in (".npz", ".zip")]
    tracks = [p for p in args.paths if p.suffix == ".json"]
    args.genome = networks[0] if networks else DEFAULT_MODEL
    args.track = tracks[0] if tracks else DEFAULT_TRACK
    if args.gif is not None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    from drive import DriveApp

    from sim.generator import track_from_seed

    track = track_from_seed(args.seed, args.difficulty) if args.seed is not None else Track.load(args.track)
    pygame.init()
    if args.genome.suffix == ".zip":
        controls, mode = ppo_controls(args.genome, track)
        app = DriveApp(track, hint=f"PPO ({mode}) driving")
    else:
        network, genome = load_genome(args.genome)
        app = DriveApp(track, hint=f"network {network.sizes} driving")
        controls = network_controls(network, genome)
    if args.gif is not None:
        frames = record_gif(app, controls, args.gif)
        print(f"{app.race.status.value} after {app.race.elapsed:.2f} s, {frames} frames saved to {args.gif}")
        pygame.quit()
        return
    screen = pygame.display.set_mode(app.size)
    pygame.display.set_caption(f"{args.genome} on {args.track if args.seed is None else f'random track {args.seed}'}")
    font = pygame.font.SysFont("segoeui,helveticaneue,dejavusans", 17)
    clock = pygame.time.Clock()
    while app.running:
        for event in pygame.event.get():
            app.handle_event(event)
        app.update(*controls(app))
        app.draw(screen, font)
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    main()
