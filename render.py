"""Pygame drawing shared by the editor and the driving sandbox.

A Painter owns the textures and the car sprites. The static part of a track
(grass, asphalt, kerbs, lines) is rendered once into a layer and reused every
frame until the track changes.
"""

import numpy as np
import pygame

from sim.car import Car
from sim.geometry import normals
from sim.sensors import Sensors
from sim.track import Track

GRASS_DARK = (44, 102, 52)
GRASS_LIGHT = (54, 116, 60)
ASPHALT = (54, 56, 62)
ROAD_EDGE = (28, 30, 34)
EDGE_LINE = (236, 236, 230)
CENTER_DASH = (210, 205, 170)
KERB_RED = (206, 46, 46)
KERB_WHITE = (240, 240, 240)
CHECKER_DARK = (24, 24, 26)
CHECKER_LIGHT = (245, 245, 245)
BARRIER = (210, 70, 50)
WALL_BAD = (255, 70, 70)
GATE = (84, 86, 94)
GATE_NEXT = (250, 205, 70)
START = (90, 220, 120)
CAR = (40, 120, 235)
CAR_CRASHED = (225, 55, 55)
CAR_FINISHED = (50, 190, 100)
GHOST = (150, 158, 172)
GLASS = (22, 34, 56)
TYRE = (18, 18, 20)
TEXT = (240, 240, 240)
TEXT_DIM = (170, 176, 186)
PANEL = (16, 18, 24, 190)
BAR_BACK = (60, 64, 74)
BAR_FILL = (90, 220, 120)
RAY_NEAR = (255, 80, 60)
RAY_FAR = (110, 230, 140)

KERB_DEPTH = 6.0
EDGE_INSET = 4.0
KERB_CURVATURE = 1.0 / 120.0
SPRITE_SCALE = 4


def _noise(size: tuple[int, int], rng: np.random.Generator, sigma: float) -> np.ndarray:
    return rng.normal(0.0, sigma, (size[0], size[1], 1))


def grass_texture(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(size[0]), np.arange(size[1]), indexing="ij")
    stripes = ((xs + 0.45 * ys) // 56).astype(int) % 2
    base = np.where(stripes[..., None] == 1, GRASS_LIGHT, GRASS_DARK).astype(float)
    return np.clip(base + _noise(size, rng, 4.0), 0, 255)


def asphalt_texture(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    base = np.full((size[0], size[1], 3), ASPHALT, dtype=float)
    specks = (rng.random((size[0], size[1], 1)) < 0.015) * 18.0
    return np.clip(base + _noise(size, rng, 3.5) + specks, 0, 255)


def offset_line(track: Track, distance: float) -> np.ndarray:
    """A polyline parallel to the centerline, positive toward the left wall."""
    return track.centerline + normals(track.centerline, track.closed) * distance


def curvature(track: Track) -> np.ndarray:
    pts = track.centerline
    ahead = np.roll(pts, -1, axis=0) - pts
    angles = np.arctan2(ahead[:, 1], ahead[:, 0])
    turn = (np.roll(angles, -1) - angles + np.pi) % (2 * np.pi) - np.pi
    step = np.maximum(np.linalg.norm(ahead, axis=1), 1e-9)
    kappa = turn / step
    if not track.closed:
        kappa[-2:] = 0.0
    return kappa


def kerb_mask(track: Track, spread: int = 3) -> np.ndarray:
    tight = np.abs(curvature(track)) > KERB_CURVATURE
    grown = tight.copy()
    for shift in range(1, spread + 1):
        grown |= np.roll(tight, shift) | np.roll(tight, -shift)
    if not track.closed:
        grown[:2] = False
        grown[-2:] = False
    return grown


class Painter:
    def __init__(self, size: tuple[int, int], seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.size = size
        self.grass = grass_texture(size, rng)
        self.asphalt = asphalt_texture(size, rng)
        self.background = pygame.surfarray.make_surface(self.grass.astype(np.uint8))
        self._layer_key: tuple | None = None
        self._layer: pygame.Surface | None = None
        self._sprites: dict[tuple[int, int, int], tuple[pygame.Surface, pygame.Surface]] = {}

    def track_layer(self, track: Track, show_gates: bool = False) -> pygame.Surface:
        key = (track.control_points.tobytes(), track.width, track.closed, show_gates)
        if key != self._layer_key or self._layer is None:
            self._layer = self._render_track(track, show_gates)
            self._layer_key = key
        return self._layer

    def _road_mask(self, track: Track) -> np.ndarray:
        mask = pygame.Surface(self.size)
        mask.fill((0, 0, 0))
        left, right = track.walls
        count = len(left) if track.closed else len(left) - 1
        for i in range(count):
            j = (i + 1) % len(left)
            pygame.draw.polygon(mask, (255, 255, 255), [left[i], left[j], right[j], right[i]])
        return pygame.surfarray.array_red(mask) > 0

    def _render_track(self, track: Track, show_gates: bool) -> pygame.Surface:
        road = self._road_mask(track)[..., None]
        pixels = np.where(road, self.asphalt, self.grass).astype(np.uint8)
        layer = pygame.surfarray.make_surface(pixels)
        half = track.width / 2
        if show_gates:
            for gate in track.checkpoints()[1:]:
                pygame.draw.line(layer, GATE, gate[:2], gate[2:], 1)
        if track.width >= 50:
            self._draw_center_dashes(layer, track)
        for side in (1.0, -1.0):
            edge = offset_line(track, side * (half - EDGE_INSET))
            pygame.draw.lines(layer, EDGE_LINE, track.closed, edge, 2)
        self._draw_kerbs(layer, track)
        for wall in track.walls:
            pygame.draw.aalines(layer, ROAD_EDGE, track.closed, wall)
        self._draw_checkered(layer, track, 0)
        if not track.closed:
            self._draw_checkered(layer, track, len(track.checkpoints()) - 1)
            cap = track.wall_segments()[-1]
            pygame.draw.line(layer, BARRIER, cap[:2], cap[2:], 5)
        return layer

    def _draw_center_dashes(self, layer: pygame.Surface, track: Track) -> None:
        pts = track.centerline
        last = len(pts) if track.closed else len(pts) - 2
        for i in range(0, last, 4):
            pygame.draw.line(layer, CENTER_DASH, pts[i % len(pts)], pts[(i + 2) % len(pts)], 2)

    def _draw_kerbs(self, layer: pygame.Surface, track: Track) -> None:
        mask = kerb_mask(track)
        half = track.width / 2
        count = len(mask) if track.closed else len(mask) - 1
        for side in (1.0, -1.0):
            outer = offset_line(track, side * half)
            inner = offset_line(track, side * (half - KERB_DEPTH))
            for i in range(count):
                if not mask[i]:
                    continue
                j = (i + 1) % len(mask)
                color = KERB_RED if (i // 2) % 2 else KERB_WHITE
                pygame.draw.polygon(layer, color, [outer[i], outer[j], inner[j], inner[i]])

    def _draw_checkered(self, layer: pygame.Surface, track: Track, gate_index: int) -> None:
        gate = track.checkpoints()[gate_index]
        a, b = gate[:2], gate[2:]
        across = b - a
        span = float(np.linalg.norm(across))
        across /= span
        forward = np.array([-across[1], across[0]])
        pts = track.centerline
        travel = pts[1] - pts[0] if gate_index == 0 else pts[-1] - pts[-2]
        if np.dot(forward, travel) < 0:
            forward = -forward
        cells = max(int(round(span / 6.0)), 2)
        cell = span / cells
        for row in range(2):
            for col in range(cells):
                corner = a + across * (col * cell) + forward * (row * cell - cell)
                color = CHECKER_LIGHT if (row + col) % 2 else CHECKER_DARK
                pygame.draw.polygon(
                    layer,
                    color,
                    [corner, corner + across * cell, corner + across * cell + forward * cell, corner + forward * cell],
                )

    def draw_track(
        self,
        surface: pygame.Surface,
        track: Track,
        warn: bool = False,
        next_gate: int | None = None,
        show_gates: bool = False,
        show_start_arrow: bool = False,
    ) -> None:
        surface.blit(self.track_layer(track, show_gates), (0, 0))
        if next_gate is not None:
            gate = track.checkpoints()[next_gate]
            pygame.draw.line(surface, GATE_NEXT, gate[:2], gate[2:], 2)
        if warn:
            for seg in track.wall_segments():
                pygame.draw.line(surface, WALL_BAD, seg[:2], seg[2:], 3)
        if show_start_arrow:
            position, heading = track.start_pose()
            tip = position + 18 * np.array([np.cos(heading), np.sin(heading)])
            side = 8 * np.array([-np.sin(heading), np.cos(heading)])
            pygame.draw.polygon(surface, START, [tip, position + side, position - side])

    def draw_background(self, surface: pygame.Surface) -> None:
        surface.blit(self.background, (0, 0))

    def _car_sprites(self, car: Car, color: tuple[int, int, int]) -> tuple[pygame.Surface, pygame.Surface]:
        if color not in self._sprites:
            self._sprites[color] = self._build_car_sprites(car, color)
        return self._sprites[color]

    @staticmethod
    def _build_car_sprites(car: Car, color: tuple[int, int, int]) -> tuple[pygame.Surface, pygame.Surface]:
        s = SPRITE_SCALE
        length, width = int(car.params.length * s), int(car.params.width * s)
        sprite = pygame.Surface((length, width), pygame.SRCALPHA)
        wheel_w, wheel_h = int(length * 0.2), int(width * 0.18)
        for x in (int(length * 0.12), int(length * 0.68)):
            pygame.draw.rect(sprite, TYRE, (x, 0, wheel_w, wheel_h), border_radius=3)
            pygame.draw.rect(sprite, TYRE, (x, width - wheel_h, wheel_w, wheel_h), border_radius=3)
        body = pygame.Rect(0, int(width * 0.1), length, int(width * 0.8))
        pygame.draw.rect(sprite, color, body, border_radius=int(width * 0.3))
        highlight = tuple(min(255, c + 60) for c in color)
        pygame.draw.rect(sprite, highlight, (int(length * 0.08), width // 2 - 2, int(length * 0.84), 4), border_radius=2)
        front = int(length * 0.62)
        pygame.draw.polygon(
            sprite,
            GLASS,
            [
                (front, int(width * 0.2)),
                (front + int(length * 0.14), int(width * 0.28)),
                (front + int(length * 0.14), int(width * 0.72)),
                (front, int(width * 0.8)),
            ],
        )
        pygame.draw.rect(sprite, GLASS, (int(length * 0.16), int(width * 0.26), int(length * 0.1), int(width * 0.48)))
        shadow = pygame.Surface((length, width), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (0, 0, 0, 90), body, border_radius=int(width * 0.3))
        return sprite, shadow

    def draw_car(self, surface: pygame.Surface, car: Car, color: tuple[int, int, int] = CAR) -> None:
        sprite, shadow = self._car_sprites(car, color)
        angle = -np.degrees(car.heading)
        for image, offset in ((shadow, (2.5, 2.5)), (sprite, (0.0, 0.0))):
            rotated = pygame.transform.rotozoom(image, angle, 1.0 / SPRITE_SCALE)
            center = (car.position[0] + offset[0], car.position[1] + offset[1])
            surface.blit(rotated, rotated.get_rect(center=center))

    def draw_sensors(self, surface: pygame.Surface, car: Car, walls: np.ndarray, sensors: Sensors) -> None:
        """Each ray from the car to what it sees, red when a wall is close, green when far."""
        ends = sensors.hit_points(car, walls)
        readings = np.linalg.norm(ends - car.position, axis=1) / sensors.max_range
        for end, reading in zip(ends, readings):
            color = tuple(int(n + (f - n) * reading) for n, f in zip(RAY_NEAR, RAY_FAR))
            pygame.draw.line(surface, color, car.position, end, 2)
            if reading < 1.0:
                pygame.draw.circle(surface, color, (int(end[0]), int(end[1])), 4)


def draw_panel(
    surface: pygame.Surface,
    font: pygame.font.Font,
    lines: list[str],
    progress: float | None = None,
    accent: str | None = None,
) -> None:
    """Rounded translucent panel in the top-left corner with text and an optional progress bar."""
    rows = [font.render(text, True, TEXT if i == 0 else TEXT_DIM) for i, text in enumerate(lines)]
    if accent:
        rows.append(font.render(accent, True, GATE_NEXT))
    line_h = font.get_linesize()
    pad = 10
    bar_h = 8 if progress is not None else 0
    width = max(r.get_width() for r in rows) + 2 * pad
    height = line_h * len(rows) + 2 * pad + (bar_h + 6 if bar_h else 0)
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(panel, PANEL, panel.get_rect(), border_radius=10)
    for i, row in enumerate(rows):
        panel.blit(row, (pad, pad + i * line_h))
    if progress is not None:
        bar = pygame.Rect(pad, height - pad - bar_h, width - 2 * pad, bar_h)
        pygame.draw.rect(panel, BAR_BACK, bar, border_radius=4)
        fill = bar.copy()
        fill.width = int(bar.width * float(np.clip(progress, 0.0, 1.0)))
        if fill.width > 0:
            pygame.draw.rect(panel, BAR_FILL, fill, border_radius=4)
    surface.blit(panel, (12, 12))
