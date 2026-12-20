// Line-for-line port of sim/geometry.py. Points are [x, y] arrays, segments [x1, y1, x2, y2].
// Arithmetic follows NumPy's evaluation order so results match the Python simulator to the last bits.

const norm = (x, y) => Math.sqrt(x * x + y * y);

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** Smooth curve through every control point (uniform Catmull-Rom). */
export function catmullRom(points, closed, samplesPerSegment = 16) {
  const pts = points.map(([x, y]) => [x, y]);
  if (pts.length < 3) return pts;
  let padded;
  let segmentCount;
  if (closed) {
    padded = [pts[pts.length - 1], ...pts, pts[0], pts[1]];
    segmentCount = pts.length;
  } else {
    const n = pts.length;
    const head = [2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1]];
    const tail = [2 * pts[n - 1][0] - pts[n - 2][0], 2 * pts[n - 1][1] - pts[n - 2][1]];
    padded = [head, ...pts, tail];
    segmentCount = n - 1;
  }
  const curve = [];
  for (let i = 0; i < segmentCount; i++) {
    const [p0, p1, p2, p3] = [padded[i], padded[i + 1], padded[i + 2], padded[i + 3]];
    for (let k = 0; k < samplesPerSegment; k++) {
      const t = k / samplesPerSegment;
      const t2 = t * t;
      const t3 = t * t * t;
      const point = [0, 1].map(
        (c) =>
          0.5 *
          (2 * p1[c] +
            (p2[c] - p0[c]) * t +
            (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t2 +
            (3 * p1[c] - p0[c] - 3 * p2[c] + p3[c]) * t3),
      );
      curve.push(point);
    }
  }
  if (!closed) curve.push(pts[pts.length - 1].slice());
  return curve;
}

/** np.linspace(start, stop, num, endpoint). */
function linspace(start, stop, num, endpoint) {
  const div = endpoint ? num - 1 : num;
  const step = (stop - start) / div;
  const out = new Array(num);
  for (let i = 0; i < num; i++) out[i] = i * step + start;
  if (endpoint && num > 1) out[num - 1] = stop;
  return out;
}

/** np.interp for increasing xp, including NumPy's handling of the last point and exact hits. */
function interp(x, xp, fp) {
  const n = xp.length;
  if (x > xp[n - 1]) return fp[n - 1];
  if (x < xp[0]) return fp[0];
  // j = last index with xp[j] <= x
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xp[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  const j = lo - 1;
  if (j === n - 1) return fp[j];
  if (xp[j] === x) return fp[j];
  const slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
  return slope * (x - xp[j]) + fp[j];
}

/** Points spaced evenly by arc length along a polyline. */
export function resample(polyline, spacing, closed) {
  let pts = polyline.map(([x, y]) => [x, y]);
  if (closed) pts = [...pts, pts[0]];
  const arc = [0];
  for (let i = 1; i < pts.length; i++) {
    arc.push(arc[i - 1] + norm(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  }
  const total = arc[arc.length - 1];
  if (total === 0) return [pts[0].slice()];
  const count = Math.max(roundHalfEven(total / spacing), 2);
  const targets = linspace(0, total, count, !closed);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  return targets.map((t) => [interp(t, arc, xs), interp(t, arc, ys)]);
}

/** Unit left-hand normals at each point, from central differences (np.gradient at open ends). */
export function normals(polyline, closed) {
  const n = polyline.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    let tx;
    let ty;
    if (closed) {
      const next = polyline[(i + 1) % n];
      const prev = polyline[(i - 1 + n) % n];
      tx = next[0] - prev[0];
      ty = next[1] - prev[1];
    } else if (i === 0) {
      tx = polyline[1][0] - polyline[0][0];
      ty = polyline[1][1] - polyline[0][1];
    } else if (i === n - 1) {
      tx = polyline[n - 1][0] - polyline[n - 2][0];
      ty = polyline[n - 1][1] - polyline[n - 2][1];
    } else {
      tx = (polyline[i + 1][0] - polyline[i - 1][0]) / 2.0;
      ty = (polyline[i + 1][1] - polyline[i - 1][1]) / 2.0;
    }
    const length = Math.max(norm(tx, ty), 1e-9);
    tx /= length;
    ty /= length;
    out[i] = [-ty, tx];
  }
  return out;
}

/** Segments [x1, y1, x2, y2] joining consecutive points (and the last to the first when closed). */
export function polylineSegments(polyline, closed) {
  const out = [];
  const count = closed ? polyline.length : polyline.length - 1;
  for (let i = 0; i < count; i++) {
    const a = polyline[i];
    const b = polyline[(i + 1) % polyline.length];
    out.push([a[0], a[1], b[0], b[1]]);
  }
  return out;
}

/** Does segment a cross segment b. */
export function segmentsIntersect(a, b) {
  const rx = a[2] - a[0];
  const ry = a[3] - a[1];
  const sx = b[2] - b[0];
  const sy = b[3] - b[1];
  const denom = rx * sy - ry * sx;
  const qpx = b[0] - a[0];
  const qpy = b[1] - a[1];
  const t = (qpx * sy - qpy * sx) / denom;
  const u = (qpx * ry - qpy * rx) / denom;
  return Math.abs(denom) > 1e-12 && t >= 0 && t <= 1 && u >= 0 && u <= 1;
}
