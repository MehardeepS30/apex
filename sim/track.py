import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sim.geometry import catmull_rom, normals, polyline_segments, resample, segments_intersect
from sim.grid import WallGrid

CENTERLINE_SPACING = 8.0
CHECKPOINT_SPACING = 40.0


@dataclass
class Track:
    """A track is a set of control points, a width, and whether it loops.

    Everything else (smoothed centerline, walls, checkpoint gates) is derived.
    """

    control_points: np.ndarray
    width: float = 70.0
    closed: bool = False
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.control_points = np.asarray(self.control_points, dtype=float).reshape(-1, 2)
        if self.width <= 0:
            raise ValueError("width must be positive")

    @property
    def is_valid(self) -> bool:
        return len(self.control_points) >= (3 if self.closed else 2)

    def _derived(self, key: str, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    @property
    def centerline(self) -> np.ndarray:
        def build() -> np.ndarray:
            smooth = catmull_rom(self.control_points, self.closed)
            return resample(smooth, CENTERLINE_SPACING, self.closed)

        return self._derived("centerline", build)

    @property
    def length(self) -> float:
        pts = self.centerline
        if self.closed:
            pts = np.vstack([pts, pts[0]])
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    @property
    def walls(self) -> tuple[np.ndarray, np.ndarray]:
        def build() -> tuple[np.ndarray, np.ndarray]:
            n = normals(self.centerline, self.closed) * (self.width / 2)
            return self.centerline + n, self.centerline - n

        return self._derived("walls", build)

    def wall_segments(self) -> np.ndarray:
        """Every wall as (M, 4) segments. Open tracks get a cap behind the start."""

        def build() -> np.ndarray:
            left, right = self.walls
            parts = [polyline_segments(left, self.closed), polyline_segments(right, self.closed)]
            if not self.closed:
                parts.append(np.hstack([left[0], right[0]])[None, :])
            return np.vstack(parts)

        return self._derived("wall_segments", build)

    def wall_grid(self, radius: float) -> WallGrid:
        """Walls bucketed by area, so each car only checks the walls within `radius` of it."""
        return self._derived(f"wall_grid_{radius:.3f}", lambda: WallGrid(self.wall_segments(), radius))

    def checkpoints(self) -> np.ndarray:
        """Gates across the road as (K, 4) segments, in driving order.

        Gate 0 is the start line. On an open track the last gate is the finish.
        On a closed track the finish is crossing gate 0 again after all others.
        """

        def build() -> np.ndarray:
            centers = resample(self.centerline, CHECKPOINT_SPACING, self.closed)
            n = normals(centers, self.closed) * (self.width / 2)
            return np.hstack([centers + n, centers - n])

        return self._derived("checkpoints", build)

    def start_pose(self) -> tuple[np.ndarray, float]:
        """Starting position and heading (radians), a little past the start line."""
        pts = self.centerline
        idx = min(2, len(pts) - 2)
        direction = pts[idx + 1] - pts[idx]
        return pts[idx].copy(), float(np.arctan2(direction[1], direction[0]))

    def self_intersects(self) -> bool:
        """True if a wall folds over itself or the two walls cross each other."""
        left, right = self.walls
        left_segs = polyline_segments(left, self.closed)
        right_segs = polyline_segments(right, self.closed)
        return bool(
            np.any(segments_intersect(left_segs, right_segs))
            or np.any(segments_intersect(left_segs, left_segs) & self._far_mask(len(left_segs)))
            or np.any(segments_intersect(right_segs, right_segs) & self._far_mask(len(right_segs)))
        )

    def _far_mask(self, count: int) -> np.ndarray:
        idx = np.arange(count)
        gap = np.abs(idx[:, None] - idx[None, :])
        if self.closed:
            gap = np.minimum(gap, count - gap)
        return gap > 2

    def to_dict(self) -> dict:
        return {
            "control_points": self.control_points.round(2).tolist(),
            "width": float(self.width),
            "closed": bool(self.closed),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Track":
        return cls(np.array(data["control_points"], dtype=float), float(data["width"]), bool(data["closed"]))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Track":
        return cls.from_dict(json.loads(Path(path).read_text()))
