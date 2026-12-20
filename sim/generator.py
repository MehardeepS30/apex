"""Random closed-loop tracks, the same track every time for the same seed.

A few control points sit around an ellipse, jittered in radius and angle.
Between each pair a midpoint is pushed sideways to add bends, then the usual
Catmull-Rom smoothing turns them into a loop. Difficulty sets how far the
points stray, so how many and how sharp the bends are. It runs from 0 to 1
for the held-out sets; training can go up to 1.5 for extra-twisty tracks.
Road width is drawn separately, from 50 to 85 px, so wide roads with sharp
bends (like the Grand Prix) and narrow ones with gentle bends both appear.
If the walls cross, the points are smoothed a little at a time until they
don't. A candidate that still crosses, or leaves the window, is thrown away
and another is drawn from the same random stream, so a seed still maps to
exactly one track.
"""

import numpy as np

from sim.geometry import resample
from sim.track import Track

WINDOW = (1100, 750)
MARGIN = 20.0
TOP_MARGIN = 100.0
MAX_ATTEMPTS = 200
MAX_DIFFICULTY = 1.5

TEST_SEEDS = tuple(range(100_000, 100_050))
VALIDATION_SEEDS = tuple(range(200_000, 200_020))
HAIRPIN_TEST_SEEDS = tuple(range(300_000, 300_020))
HAIRPIN_VALIDATION_SEEDS = tuple(range(400_000, 400_010))
TRAIN_SEED_LIMIT = 100_000
HELD_OUT = frozenset(TEST_SEEDS + VALIDATION_SEEDS + HAIRPIN_TEST_SEEDS + HAIRPIN_VALIDATION_SEEDS)


def held_out_difficulty(index: int, count: int) -> float:
    """Held-out tracks span easy to hard evenly, from 0.3 to 1.0."""
    return 0.3 + 0.7 * index / max(count - 1, 1)


def centripetal_loop(points: np.ndarray, samples: int = 24) -> np.ndarray:
    """Closed centripetal Catmull-Rom curve. Unlike the uniform kind it never loops or kinks when points are unevenly spaced."""
    padded = np.vstack([points[-1], points, points[0], points[1]])
    pieces = []
    for i in range(len(points)):
        p0, p1, p2, p3 = padded[i : i + 4]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        t = np.linspace(t1, t2, samples, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        pieces.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(pieces)


def even_control_points(points: np.ndarray, spacing: float = 60.0) -> np.ndarray:
    """Evenly spaced control points along a smooth loop through the rough points, so the track's own spline stays clean."""
    return resample(centripetal_loop(points), spacing, closed=True)


def _displace_midpoints(points: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    """Insert a point between each pair, pushed sideways by up to `amount` of the gap, to add bends."""
    nxt = np.roll(points, -1, axis=0)
    gap = nxt - points
    normal = np.column_stack([-gap[:, 1], gap[:, 0]])
    mids = (points + nxt) / 2 + normal * rng.uniform(-amount, amount, (len(points), 1))
    out = np.empty((2 * len(points), 2))
    out[0::2], out[1::2] = points, mids
    return out


def _candidate(rng: np.random.Generator, difficulty: float) -> Track:
    count = int(rng.integers(6, 9)) + int(round(4 * difficulty))
    slots = np.arange(count) / count * 2 * np.pi
    angles = slots + rng.uniform(-0.3, 0.3, count) * (2 * np.pi / count)
    radii = 1.0 - rng.uniform(0.0, 1.0, count) * (0.15 + 0.5 * difficulty)
    width = rng.uniform(50, 85)
    half_w = WINDOW[0] / 2 - MARGIN - width / 2
    half_h = (WINDOW[1] - TOP_MARGIN - MARGIN) / 2 - width / 2
    rx = half_w * rng.uniform(0.9, 1.0)
    ry = half_h * rng.uniform(0.9, 1.0)
    cx, cy = WINDOW[0] / 2, TOP_MARGIN + (WINDOW[1] - TOP_MARGIN - MARGIN) / 2
    points = np.column_stack([cx + rx * radii * np.cos(angles), cy + ry * radii * np.sin(angles)])
    points = even_control_points(_displace_midpoints(points, rng, 0.08 + 0.42 * difficulty))
    points = np.roll(points, -int(rng.integers(len(points))), axis=0)
    if rng.random() < 0.5:
        points = points[::-1].copy()
    return Track(points, width=float(width), closed=True)


def _relax(track: Track, rounds: int = 12) -> Track:
    """Smooth the control points a little at a time until the walls stop crossing, keeping as much bend as possible."""
    points = track.control_points
    for _ in range(rounds):
        if not track.self_intersects():
            break
        points = 0.5 * points + 0.25 * (np.roll(points, 1, axis=0) + np.roll(points, -1, axis=0))
        track = Track(points, width=track.width, closed=True)
    return track


def _fits(track: Track) -> bool:
    left, right = track.walls
    allpts = np.vstack([left, right])
    inside = (
        allpts[:, 0].min() >= MARGIN
        and allpts[:, 0].max() <= WINDOW[0] - MARGIN
        and allpts[:, 1].min() >= TOP_MARGIN
        and allpts[:, 1].max() <= WINDOW[1] - MARGIN
    )
    return bool(inside) and not track.self_intersects()


def _arc(center: np.ndarray, radius: float, start: float, end: float, count: int = 5) -> np.ndarray:
    angles = np.linspace(start, end, count)
    return center + radius * np.column_stack([np.cos(angles), np.sin(angles)])


def _hairpin_candidate(rng: np.random.Generator, difficulty: float) -> Track:
    """A switchback: a long climb, fingers of tight U-turns, then a sweep back round to the start."""
    fingers = int(rng.integers(2, 4 + int(round(2 * min(difficulty, 1.0)))))
    hard = min(difficulty, 1.2)
    spacing = rng.uniform(70 - 30 * hard, 125 - 50 * hard)
    width = rng.uniform(26, max(27, min(62, spacing - 10)))
    left, top, bottom = 40.0 + width / 2, TOP_MARGIN + width / 2 + 10, WINDOW[1] - MARGIN - width / 2 - 25
    room = WINDOW[0] - MARGIN - width / 2 - 40 - left - 2 * fingers * spacing
    if room < 120:
        spacing = (WINDOW[0] - MARGIN - 180 - left) / (2 * fingers)
        room = 120
    depth_low = top + (bottom - top) * (0.35 + 0.25 * min(difficulty, 1.0))
    r = spacing / 2
    points = [np.array([left, bottom - 60])]
    for leg in range(2 * fingers + 1):
        x = left + leg * spacing
        if leg % 2 == 0:
            y_top = top + rng.uniform(0, 40)
            points.append(np.array([x, y_top + r]))
            if leg < 2 * fingers:
                points.extend(_arc(np.array([x + r, y_top + r]), r, np.pi, 2 * np.pi)[1:-1])
        else:
            y_low = depth_low + rng.uniform(-30, 50)
            tip = r * rng.uniform(1.0 - 0.4 * hard, 1.0)
            pinch = r - tip
            points.append(np.array([x, top + 40 + r]))
            points.append(np.array([x + pinch, y_low]))
            points.extend(_arc(np.array([x + r, y_low]), tip, np.pi, 0.0)[1:-1])
            points.append(np.array([x + spacing - pinch, y_low]))
    last_x = left + 2 * fingers * spacing
    sweep = rng.uniform(0.6, 1.0) * room
    points.append(np.array([last_x + sweep * 0.5, top + 10]))
    points.append(np.array([last_x + sweep, top + (bottom - top) * 0.45]))
    points.append(np.array([last_x + sweep * 0.6, bottom]))
    points.append(np.array([(left + last_x) / 2, bottom - rng.uniform(0, 30)]))
    points.append(np.array([left + 20, bottom - 10]))
    raw = np.array(points)
    if rng.random() < 0.5:
        raw[:, 0] = WINDOW[0] - raw[:, 0]
    if rng.random() < 0.5:
        raw[:, 1] = TOP_MARGIN + (WINDOW[1] - MARGIN) - raw[:, 1]
    control = resample(centripetal_loop(raw), 14.0, closed=True)
    control = np.roll(control, -int(rng.integers(len(control))), axis=0)
    if rng.random() < 0.5:
        control = control[::-1].copy()
    return Track(control, width=float(width), closed=True)


def generate_track(rng: np.random.Generator, difficulty: float, kind: str = "loop") -> Track:
    """kind is "loop" for blob-shaped circuits or "hairpin" for switchbacks with tight U-turns."""
    difficulty = float(np.clip(difficulty, 0.0, MAX_DIFFICULTY))
    make = {"loop": _candidate, "hairpin": _hairpin_candidate}[kind]
    for _ in range(MAX_ATTEMPTS):
        track = _relax(make(rng, difficulty))
        if _fits(track):
            return track
    raise RuntimeError("could not generate a valid track; difficulty settings may be too extreme")


def track_from_seed(seed: int, difficulty: float, kind: str = "loop") -> Track:
    return generate_track(np.random.default_rng(seed), difficulty, kind)


def held_out_tracks(seeds: tuple[int, ...] = TEST_SEEDS, kind: str = "loop") -> list[Track]:
    return [track_from_seed(s, held_out_difficulty(i, len(seeds)), kind) for i, s in enumerate(seeds)]


def training_seed(rng: np.random.Generator) -> int:
    seed = int(rng.integers(0, TRAIN_SEED_LIMIT))
    assert seed not in HELD_OUT, "training must never see a held-out seed"
    return seed
