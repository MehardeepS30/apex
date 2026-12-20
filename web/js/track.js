// Port of sim/track.py: a track is control points, a width and whether it loops.
// Everything else (smoothed centerline, walls, checkpoint gates) is derived and cached.
import { catmullRom, normals, polylineSegments, resample, roundHalfEven, segmentsIntersect } from "./geometry.js";

export const CENTERLINE_SPACING = 8.0;
export const CHECKPOINT_SPACING = 40.0;

const offset = (points, dirs, scale, sign) =>
  points.map((p, i) => [p[0] + sign * dirs[i][0] * scale, p[1] + sign * dirs[i][1] * scale]);

export class Track {
  constructor(controlPoints, width = 70.0, closed = false) {
    this.controlPoints = controlPoints.map(([x, y]) => [Number(x), Number(y)]);
    this.width = Number(width);
    this.closed = Boolean(closed);
    if (!(this.width > 0)) throw new Error("width must be positive");
    this._cache = new Map();
  }

  get isValid() {
    return this.controlPoints.length >= (this.closed ? 3 : 2);
  }

  _derived(key, build) {
    if (!this._cache.has(key)) this._cache.set(key, build());
    return this._cache.get(key);
  }

  get centerline() {
    return this._derived("centerline", () =>
      resample(catmullRom(this.controlPoints, this.closed), CENTERLINE_SPACING, this.closed),
    );
  }

  get length() {
    return this._derived("length", () => {
      let pts = this.centerline;
      if (this.closed) pts = [...pts, pts[0]];
      let total = 0;
      for (let i = 1; i < pts.length; i++) {
        const dx = pts[i][0] - pts[i - 1][0];
        const dy = pts[i][1] - pts[i - 1][1];
        total += Math.sqrt(dx * dx + dy * dy);
      }
      return total;
    });
  }

  get walls() {
    return this._derived("walls", () => {
      const n = normals(this.centerline, this.closed);
      const half = this.width / 2;
      return { left: offset(this.centerline, n, half, 1), right: offset(this.centerline, n, half, -1) };
    });
  }

  /** Every wall as [x1, y1, x2, y2]. Open tracks get a cap behind the start. */
  wallSegments() {
    return this._derived("wallSegments", () => {
      const { left, right } = this.walls;
      const parts = [...polylineSegments(left, this.closed), ...polylineSegments(right, this.closed)];
      if (!this.closed) parts.push([left[0][0], left[0][1], right[0][0], right[0][1]]);
      return parts;
    });
  }

  /** Gates across the road in driving order. Gate 0 is the start line. */
  checkpoints() {
    return this._derived("checkpoints", () => {
      const centers = resample(this.centerline, CHECKPOINT_SPACING, this.closed);
      const n = normals(centers, this.closed);
      const half = this.width / 2;
      return centers.map((c, i) => [
        c[0] + n[i][0] * half,
        c[1] + n[i][1] * half,
        c[0] - n[i][0] * half,
        c[1] - n[i][1] * half,
      ]);
    });
  }

  /** Starting position and heading (radians), a little past the start line. */
  startPose() {
    const pts = this.centerline;
    const idx = Math.min(2, pts.length - 2);
    const dx = pts[idx + 1][0] - pts[idx][0];
    const dy = pts[idx + 1][1] - pts[idx][1];
    return { position: pts[idx].slice(), heading: Math.atan2(dy, dx) };
  }

  /** True if a wall folds over itself or the two walls cross each other. */
  selfIntersects() {
    return this._derived("selfIntersects", () => {
      const { left, right } = this.walls;
      const L = polylineSegments(left, this.closed);
      const R = polylineSegments(right, this.closed);
      for (const a of L) for (const b of R) if (segmentsIntersect(a, b)) return true;
      return this._foldsOnItself(L) || this._foldsOnItself(R);
    });
  }

  _foldsOnItself(segments) {
    const count = segments.length;
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < count; j++) {
        let gap = Math.abs(i - j);
        if (this.closed) gap = Math.min(gap, count - gap);
        if (gap > 2 && segmentsIntersect(segments[i], segments[j])) return true;
      }
    }
    return false;
  }

  toDict() {
    return {
      control_points: this.controlPoints.map((p) => p.map((v) => roundHalfEven(v * 100) / 100)),
      width: this.width,
      closed: this.closed,
    };
  }

  static fromDict(d) {
    return new Track(d.control_points, d.width, d.closed);
  }
}
