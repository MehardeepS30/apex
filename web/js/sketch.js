// Pen-and-paper drawing helpers: a seeded random generator and a wobbly double-stroke line.

/** Small deterministic PRNG, so the same track always gets the same wobble. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Draw a polyline as if by hand: each pass is offset sideways by a slow, smooth wobble.
 * points: [[x, y], ...]. Uses the context's current strokeStyle and lineWidth.
 */
export function sketchLine(ctx, points, { seed = 1, wobble = 1.2, passes = 2, closed = false } = {}) {
  if (points.length < 2) return;
  const rand = mulberry32(seed);
  const n = points.length;
  for (let pass = 0; pass < passes; pass++) {
    const phase1 = rand() * Math.PI * 2;
    const phase2 = rand() * Math.PI * 2;
    const f1 = 0.15 + rand() * 0.2;
    const f2 = 0.03 + rand() * 0.05;
    ctx.beginPath();
    const count = closed ? n + 1 : n;
    for (let k = 0; k < count; k++) {
      const i = k % n;
      const prev = points[Math.max(0, i - 1)];
      const next = points[Math.min(n - 1, i + 1)];
      let dx = next[0] - prev[0];
      let dy = next[1] - prev[1];
      const len = Math.hypot(dx, dy) || 1;
      dx /= len;
      dy /= len;
      const off = (wobble * (Math.sin(k * f1 + phase1) + 0.6 * Math.sin(k * f2 + phase2))) / 1.6;
      const x = points[i][0] - dy * off;
      const y = points[i][1] + dx * off;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}
