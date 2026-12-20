import numpy as np


def catmull_rom(points: np.ndarray, closed: bool, samples_per_segment: int = 16) -> np.ndarray:
    """Smooth curve through every control point. Returns (M, 2)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return pts.copy()
    if closed:
        padded = np.vstack([pts[-1], pts, pts[0], pts[1]])
        segment_count = len(pts)
    else:
        padded = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
        segment_count = len(pts) - 1
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    pieces = []
    for i in range(segment_count):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        pieces.append(
            0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (3 * p1 - p0 - 3 * p2 + p3) * t3)
        )
    curve = np.vstack(pieces)
    if not closed:
        curve = np.vstack([curve, pts[-1]])
    return curve


def resample(polyline: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    """Points spaced evenly by arc length along a polyline."""
    pts = np.asarray(polyline, dtype=float)
    if closed:
        pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = arc[-1]
    if total == 0.0:
        return pts[:1].copy()
    count = max(int(round(total / spacing)), 2)
    targets = np.linspace(0.0, total, count, endpoint=not closed)
    xs = np.interp(targets, arc, pts[:, 0])
    ys = np.interp(targets, arc, pts[:, 1])
    return np.column_stack([xs, ys])


def normals(polyline: np.ndarray, closed: bool) -> np.ndarray:
    """Unit left-hand normals at each point, from central differences."""
    pts = np.asarray(polyline, dtype=float)
    if closed:
        tangent = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        tangent = np.gradient(pts, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-tangent[:, 1], tangent[:, 0]])


def polyline_segments(polyline: np.ndarray, closed: bool) -> np.ndarray:
    """(M, 4) array of x1, y1, x2, y2."""
    pts = np.asarray(polyline, dtype=float)
    ends = np.roll(pts, -1, axis=0) if closed else pts[1:]
    starts = pts if closed else pts[:-1]
    return np.hstack([starts, ends])


def segments_intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean (..., len(a), len(b)) matrix: does segment a[i] cross segment b[j].

    Leading batch dimensions broadcast, so (N, A, 4) against (N, B, 4) gives (N, A, B).
    """
    a = np.asarray(a, dtype=float)[..., :, None, :]
    b = np.asarray(b, dtype=float)[..., None, :, :]
    p, r = a[..., :2], a[..., 2:] - a[..., :2]
    q, s = b[..., :2], b[..., 2:] - b[..., :2]
    denom = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / denom
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / denom
    return (np.abs(denom) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)


def segments_intersect_pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean (N,): does segment a[i] cross segment b[i]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    p, r = a[:, :2], a[:, 2:] - a[:, :2]
    q, s = b[:, :2], b[:, 2:] - b[:, :2]
    denom = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / denom
        u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / denom
    return (np.abs(denom) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
