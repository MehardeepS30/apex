"""A top-down camera that rides with the car, as the pixel agent's only input.

The track is drawn once as a grayscale map (road white, everything else black).
Each step a square patch around the car is cut out of that map and rotated so
the car always points up, with the car near the bottom so most of the view is
the road ahead, then shrunk to a small square image.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from sim.track import Track

PAD = 400


@dataclass(frozen=True)
class CameraConfig:
    size: int = 84
    view: float = 240.0
    ahead: float = 0.7


class Camera:
    def __init__(self, track: Track, config: CameraConfig = CameraConfig()) -> None:
        self.config = config
        left, right = track.walls
        points = np.vstack([left, right])
        self.origin = points.min(axis=0) - PAD
        extent = points.max(axis=0) + PAD - self.origin
        self.map = np.zeros((int(np.ceil(extent[1])), int(np.ceil(extent[0]))), dtype=np.uint8)
        count = len(left) if track.closed else len(left) - 1
        quads = []
        for i in range(count):
            j = (i + 1) % len(left)
            quads.append(np.array([left[i], left[j], right[j], right[i]]) - self.origin)
        cv2.fillPoly(self.map, [np.round(q * 4).astype(np.int32) for q in quads], 255, lineType=cv2.LINE_8, shift=2)

    def image(self, position: np.ndarray, heading: float) -> np.ndarray:
        """The (size, size) uint8 view from a car at `position` facing `heading`."""
        size, view = self.config.size, self.config.view
        scale = size / view
        forward = np.array([np.cos(heading), np.sin(heading)])
        right = np.array([-forward[1], forward[0]])
        centre = np.asarray(position, dtype=float) - self.origin + forward * view * (self.config.ahead - 0.5)
        rows = np.vstack([right * scale, -forward * scale])
        offset = np.array([size / 2, size / 2]) - rows @ centre
        matrix = np.column_stack([rows, offset])
        return cv2.warpAffine(self.map, matrix, (size, size), flags=cv2.INTER_AREA, borderValue=0)
