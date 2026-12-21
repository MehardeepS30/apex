"""Notebook-style figures for the README, drawn from real runs.

    python -m tools.make_figures pipeline     docs/pipeline_sketch.png
    python -m tools.make_figures first_try    docs/first_try.png       loops-only car vs hairpin car on the hand-drawn track
    python -m tools.make_figures camera       docs/camera_sketch.png   what the camera car sees
    python -m tools.make_figures validation   docs/validation_sketch.png   both camera runs, from results/
    python -m tools.make_figures banner       docs/apex_banner.png and docs/social_preview.png (camera car's line)

Text uses Ink Free (ships with Windows), falling back to Segoe Print or Comic Sans. Fonts are only rendered, never stored.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from evaluation.benchmark import time_limit_for  # noqa: E402
from evo.network import load_genome  # noqa: E402
from sim.race import Race, Status  # noqa: E402
from sim.sensors import Sensors, observe  # noqa: E402
from sim.track import Track  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
INK = "#1f2a44"
PENCIL = "#8a8f99"
RED = "#d64933"
BLUE = "#2e86ab"
PAPER = "#fffef9"
GRID = "#e6ebf2"


def hand_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Ink Free", "Segoe Print", "Comic Sans MS"):
        if name in names:
            return name
    return "sans-serif"


FONT = hand_font()


def paper(fig_w: float, fig_h: float, dpi: int = 100):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, fig_w * dpi)
    ax.set_ylim(fig_h * dpi, 0)
    for x in np.arange(0, fig_w * dpi, 25):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    for y in np.arange(0, fig_h * dpi, 25):
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
    ax.axis("off")
    return fig, ax


def wobble(points: np.ndarray, amount: float, seed: int) -> np.ndarray:
    """Offset a polyline sideways by a slow, smooth wobble, like a pen line."""
    rng = np.random.default_rng(seed)
    n = len(points)
    k = np.arange(n)
    off = amount * (np.sin(k * rng.uniform(0.15, 0.35) + rng.uniform(0, 6)) + 0.6 * np.sin(k * rng.uniform(0.03, 0.08) + rng.uniform(0, 6))) / 1.6
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    return points + np.column_stack([-tangent[:, 1], tangent[:, 0]]) * off[:, None]


def draw_track(ax, track: Track, offset=(0.0, 0.0), scale: float = 1.0, seed: int = 1, color: str = INK) -> None:
    left, right = (w * scale + offset for w in track.walls)
    if track.closed:
        left, right = np.vstack([left, left[:1]]), np.vstack([right, right[:1]])
    poly = np.vstack([left, right[::-1]])
    ax.fill(poly[:, 0], poly[:, 1], color=INK, alpha=0.06, lw=0, zorder=1)
    for i, wall in enumerate((left, right)):
        for p in range(2):
            w = wobble(wall, 1.1, seed + 10 * i + p)
            ax.plot(w[:, 0], w[:, 1], color=color, lw=1.4, alpha=0.9, solid_capstyle="round", zorder=2)


def note(ax, xy, text, xytext, color=RED, size=15, rad=0.25) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontfamily=FONT,
        fontsize=size,
        color=color,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=6),
        zorder=6,
    )


def cross(ax, xy, color=RED, size=12) -> None:
    x, y = xy
    ax.plot([x - size, x + size], [y - size, y + size], color=color, lw=3, solid_capstyle="round", zorder=7)
    ax.plot([x - size, x + size], [y + size, y - size], color=color, lw=3, solid_capstyle="round", zorder=7)


# ---------- driving traces ----------


def trace_network(track: Track, model_file: str) -> tuple[np.ndarray, Race]:
    network, genome = load_genome(ROOT / "models" / model_file)
    race = Race(track, stall_seconds=3.0, time_limit=time_limit_for(track))
    sensors = Sensors()
    walls = track.wall_segments()
    path = [race.car.position.copy()]
    while not race.done:
        throttle, steer = network.forward(genome[None, :], observe(race.car, walls, sensors)[None, :])[0]
        race.step(float(throttle), float(steer))
        path.append(race.car.position.copy())
    return np.array(path), race


def trace_ppo(track: Track, model_path: Path) -> tuple[np.ndarray, Race]:
    from rl.agent import PPOAgent
    from rl.benchmark import detect_mode

    from rl.env import DriveEnv

    mode = detect_mode(model_path)
    agent = PPOAgent(model_path, mode, device="cpu")
    env = DriveEnv(mode=mode, track=track)
    observation, _ = env.reset(options={"track": track})
    agent.reset(observation)
    path = [env.race.car.position.copy()]
    done = False
    while not done:  # exactly PPOAgent.drive, recording where the car is after each decision
        observation, _, terminated, truncated, _ = env.step(agent.act(observation))
        path.append(env.race.car.position.copy())
        done = terminated or truncated
    return np.array(path), env.race


def outcome(race: Race) -> str:
    if race.status is Status.FINISHED:
        return f"finished in {race.elapsed:.1f} s"
    return f"{race.status.value} at {race.progress:.0%}"


# ---------- figures ----------


def fig_pipeline(out: Path) -> None:
    fig, ax = paper(16, 5.9)
    boxes = {
        "sim": (60, 160, 300, 200, "2D simulator\n\ntracks, car physics,\ncheckpoints, crashes\n60 steps a second"),
        "sensors": (470, 70, 300, 150, "9 distance sensors\n+ speed\n(10 numbers)"),
        "camera": (470, 290, 300, 150, "84 x 84 camera\nlast 4 frames\n(pixels)"),
        "ga": (880, 70, 300, 150, "genetic algorithm\n100 cars, random tracks\n(Stages 2-3)"),
        "ppo": (880, 290, 300, 150, "PPO\nreinforcement learning\n(Stage 4)"),
        "driver": (1290, 160, 260, 200, "a driver\n\nthrottle + steer\nevery decision"),
    }
    for i, (key, (x, y, w, h, text)) in enumerate(boxes.items()):
        rect = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], dtype=float)
        dense = np.vstack([np.linspace(rect[j], rect[j + 1], 30) for j in range(4)])
        for p in range(2):
            wb = wobble(dense, 1.6, 100 + 7 * i + p)
            ax.plot(wb[:, 0], wb[:, 1], color=INK, lw=1.8, zorder=3)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontfamily=FONT, fontsize=15, color=INK, zorder=4, linespacing=1.3)

    def arrow(a, b, rad=0.0, color=INK, label=None, label_xy=None):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=2, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2), zorder=5)
        if label:
            ax.text(*label_xy, label, fontfamily=FONT, fontsize=13, color=color, ha="center")

    arrow((360, 230), (470, 150), rad=-0.15)
    arrow((360, 290), (470, 365), rad=0.15)
    arrow((770, 145), (880, 145))
    arrow((770, 365), (880, 365))
    arrow((770, 190), (880, 330), rad=0.1, color=PENCIL)
    arrow((1180, 145), (1290, 230), rad=-0.15)
    arrow((1180, 365), (1290, 290), rad=0.15)
    arrow((1420, 360), (210, 360), rad=-0.23, color=RED, label="the car moves, the world changes, repeat", label_xy=(815, 560))
    ax.text(60, 40, "how Apex learns to drive", fontfamily=FONT, fontsize=24, color=INK)
    ax.text(950, 255, "(PPO also learned from the sensors)", fontfamily=FONT, fontsize=12, color=PENCIL)
    fig.savefig(out, dpi=100, facecolor=PAPER)
    plt.close(fig)


def fig_first_try(out: Path) -> None:
    track = Track.load(ROOT / "tracks" / "hand_drawn.json")
    fig, ax = paper(16, 6.3)
    panels = [
        ("any_track_h8.npz", "first try: the Stage 3 car, trained on loops only", RED),
        ("any_track_hairpins_h16.npz", "after adding hairpin tracks to training", BLUE),
    ]
    lo = np.vstack(track.walls).min(axis=0)
    hi = np.vstack(track.walls).max(axis=0)
    scale = min(740 / (hi - lo)[0], 420 / (hi - lo)[1])
    for i, (model, title, color) in enumerate(panels):
        offset = np.array([30 + i * 800, 110]) - lo * scale
        draw_track(ax, track, offset=offset, scale=scale, seed=3 + i)
        path, race = trace_network(track, model)
        pts = path * scale + offset
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2.2, alpha=0.9, zorder=5)
        ax.text(30 + i * 800, 55, title, fontfamily=FONT, fontsize=18, color=INK)
        end = pts[-1]
        if race.status is Status.CRASHED:
            cross(ax, end)
            note(ax, end, f"crashed at {race.progress:.0%}: the first tight hairpin", (40 + i * 800, 585), rad=-0.25)
        else:
            note(ax, end, f"{outcome(race)}, braking hard before every U", (40 + i * 800, 585), color=color, rad=0.25)
    fig.savefig(out, dpi=100, facecolor=PAPER)
    plt.close(fig)


def fig_camera(out: Path) -> None:
    from rl.camera import Camera

    track = Track.load(ROOT / "tracks" / "grand_prix.json")
    camera = Camera(track)
    path, _ = trace_network(track, "any_track_hairpins_h16.npz")
    picks = np.linspace(40, len(path) - 40, 5).astype(int)
    fig, ax = paper(16, 4.6)
    ax.text(40, 50, "what the camera car sees: 84 x 84 pixels, nothing else", fontfamily=FONT, fontsize=22, color=INK)
    race = Race(track)
    for i, k in enumerate(picks):
        p = path[k]
        d = path[min(k + 3, len(path) - 1)] - path[max(k - 3, 0)]
        image = camera.image(p, float(np.arctan2(d[1], d[0])))
        x0 = 40 + i * 300
        ax.imshow(image, cmap="gray", extent=(x0, x0 + 252, 352, 100), zorder=3, interpolation="nearest")
        frame = np.array([[x0, 100], [x0 + 252, 100], [x0 + 252, 352], [x0, 352], [x0, 100]], dtype=float)
        ax.plot(frame[:, 0], frame[:, 1], color=INK, lw=2, zorder=4)
        car_x, car_y = x0 + 126, 100 + 252 * 0.7  # the camera puts the car 70% of the way down
        ax.add_patch(plt.Rectangle((car_x - 5.25, car_y - 10.5), 10.5, 21, color=RED, zorder=5))
    del race
    note(ax, (166, 290), "the car, always\npointing up", (60, 410), rad=0.3, size=14)
    note(ax, (1445, 190), "road ahead\n(white)", (1380, 410), rad=-0.3, size=14)
    ax.text(470, 420, "four frames like these, stacked, so it can tell how fast it's going", fontfamily=FONT, fontsize=14, color=PENCIL)
    fig.savefig(out, dpi=100, facecolor=PAPER)
    plt.close(fig)


def read_validation(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps (millions), finish rate (%) and mean progress (%) from a validation.csv."""
    rows = list(csv.DictReader(path.open()))
    columns = (np.array([float(r[k]) for r in rows]) for k in ("steps", "finish_rate", "mean_progress"))
    steps, finish, progress = columns
    return steps / 1e6, finish * 100, progress * 100


def fig_validation(out: Path, csv_path: Path, first_run: Path) -> None:
    steps, finish, progress = read_validation(csv_path)
    old_steps, old_finish, _ = read_validation(first_run)
    with plt.xkcd(scale=0.8, length=120, randomness=2):
        plt.rcParams["font.family"] = FONT
        fig, ax = plt.subplots(figsize=(10, 4.6), dpi=100, facecolor=PAPER)
        ax.set_facecolor(PAPER)
        ax.plot(old_steps, old_finish, color=PENCIL, lw=2, label="run 1: big updates")
        ax.plot(steps, finish, color=RED, lw=2.8, label="run 2: smaller updates")
        best = int(np.lexsort((progress, finish))[-1])
        ax.annotate(f"kept this one:\n{finish[best]:.0f}% finished", xy=(steps[best], finish[best]), xytext=(steps[best] + 0.75, 103), va="center", color=RED, fontsize=13, arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
        ax.annotate("stopped here", xy=(steps[-1], finish[-1]), xytext=(steps[-1] + 0.15, finish[-1] - 22), color=RED, fontsize=11, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlabel("training steps (millions)")
        ax.set_ylabel("% of 30 validation tracks finished")
        ax.set_title("the camera car, learning from pixels", loc="left", fontsize=15)
        ax.legend(loc="lower left", frameon=False, fontsize=12)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out, dpi=100, facecolor=PAPER)
        plt.close(fig)


def fig_banner(out: Path, social: Path, model: Path) -> None:
    track = Track.load(ROOT / "tracks" / "hand_drawn.json")
    path, race = trace_ppo(track, model)
    lap, lap_race = trace_ppo(track, ROOT / "models" / "ppo_sensors.zip")
    for target, (w, h, title_size) in ((out, (16, 4.6, 92)), (social, (12.8, 6.4, 96))):
        fig, ax = paper(w, h)
        W, H = w * 100, h * 100
        lo = np.vstack(track.walls).min(axis=0)
        hi = np.vstack(track.walls).max(axis=0)
        box_w, box_h = (W * 0.58, H - 70) if target == out else (W * 0.55, H * 0.8)
        scale = min(box_w / (hi - lo)[0], box_h / (hi - lo)[1])
        x0 = W - box_w - 30
        y0 = 35 if target == out else (H - (hi - lo)[1] * scale) / 2
        offset = np.array([x0, y0]) - lo * scale
        draw_track(ax, track, offset=offset, scale=scale, seed=11)
        lap_pts = lap * scale + offset
        ax.plot(lap_pts[:, 0], lap_pts[:, 1], color=BLUE, lw=2.2, alpha=0.9, zorder=4)
        pts = path * scale + offset
        ax.plot(pts[:, 0], pts[:, 1], color=RED, lw=2.4, alpha=0.95, zorder=5)
        if race.status is Status.CRASHED:
            cross(ax, pts[-1], size=10)
        tx, ty = (50, H * 0.40) if target == out else (50, H * 0.33)
        ax.text(tx, ty, "Apex", fontfamily=FONT, fontsize=title_size, color=INK, va="center", fontweight="bold")
        ax.text(tx + 6, ty + 90, "a car that learned to drive\nfrom sensors and from pixels", fontfamily=FONT, fontsize=19, color=INK, va="top", linespacing=1.3)
        legend_y = ty + 175
        if target == out:
            blue, red = f"blue: the sensor car laps my hand-drawn track ({outcome(lap_race)})", f"red: the camera car, from pixels only ({outcome(race)})"
        else:
            blue, red = f"blue: sensor car, {outcome(lap_race)}", f"red: camera car, {outcome(race)}"
        ax.text(tx + 6, legend_y, blue, fontfamily=FONT, fontsize=12.5, color=BLUE, va="top")
        ax.text(tx + 6, legend_y + 26, red, fontfamily=FONT, fontsize=12.5, color=RED, va="top")
        fig.savefig(target, dpi=100, facecolor=PAPER)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the README figures")
    parser.add_argument("what", nargs="+", choices=["pipeline", "first_try", "camera", "validation", "banner", "all"])
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "ppo_pixels.zip")
    parser.add_argument("--csv", type=Path, default=ROOT / "results" / "ppo_pixels_validation.csv")
    args = parser.parse_args()
    jobs = {
        "pipeline": lambda: fig_pipeline(DOCS / "pipeline_sketch.png"),
        "first_try": lambda: fig_first_try(DOCS / "first_try.png"),
        "camera": lambda: fig_camera(DOCS / "camera_sketch.png"),
        "validation": lambda: fig_validation(DOCS / "validation_sketch.png", args.csv, ROOT / "results" / "ppo_pixels_run1_validation.csv"),
        "banner": lambda: fig_banner(DOCS / "apex_banner.png", DOCS / "social_preview.png", args.model),
    }
    for name in jobs if "all" in args.what else args.what:
        jobs[name]()
        print(f"made {name}")


if __name__ == "__main__":
    main()
