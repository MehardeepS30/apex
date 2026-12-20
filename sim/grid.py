"""A uniform grid that hands each car only the walls near it.

Each cell stores every wall that comes within `radius` of any point in the
cell, so for a car in that cell nothing within `radius` of it is ever missed.
Cells are padded to the same length with a dummy wall far away that no ray or
car can touch, so lookups stay plain NumPy indexing.
"""

import numpy as np

FAR = 1e9


def point_segment_distance(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Distances (P, S) from each point to each segment."""
    a, b = segments[None, :, :2], segments[None, :, 2:]
    p = points[:, None, :]
    ab = b - a
    length_sq = np.maximum((ab * ab).sum(-1), 1e-12)
    t = np.clip(((p - a) * ab).sum(-1) / length_sq, 0.0, 1.0)
    nearest = a + t[..., None] * ab
    return np.linalg.norm(p - nearest, axis=-1)


class WallGrid:
    def __init__(self, walls: np.ndarray, radius: float, cell: float = 32.0) -> None:
        self.cell = cell
        self.radius = radius
        points = walls.reshape(-1, 2)
        self.origin = points.min(axis=0) - radius
        top = points.max(axis=0) + radius
        self.shape = np.maximum(np.ceil((top - self.origin) / cell).astype(int), 1)
        gx, gy = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        centers = self.origin + (np.column_stack([gx.ravel(), gy.ravel()]) + 0.5) * cell
        reach = radius + cell * np.sqrt(0.5)
        near = point_segment_distance(centers, walls) <= reach
        width = max(int(near.sum(axis=1).max()), 1)
        pad = len(walls)
        self.index = np.full((len(centers), width), pad, dtype=int)
        for c, row in enumerate(near):
            found = np.flatnonzero(row)
            self.index[c, : found.size] = found
        self.walls = np.vstack([walls, [[FAR, FAR, FAR + 1.0, FAR]]])

    def cells_of(self, positions: np.ndarray) -> np.ndarray:
        ij = np.floor((positions - self.origin) / self.cell).astype(int)
        ij = np.clip(ij, 0, self.shape - 1)
        return ij[:, 0] * self.shape[1] + ij[:, 1]

    def gather(self, positions: np.ndarray) -> np.ndarray:
        """Nearby walls per car as (N, K, 4)."""
        return self.walls[self.index[self.cells_of(np.atleast_2d(positions))]]
