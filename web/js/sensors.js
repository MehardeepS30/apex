// Port of sim/sensors.py: nine ray-cast distance sensors from the car's centre.
// A reading is distance / range, so 0 means touching a wall and 1 means nothing within range.
import { CAR } from "./car.js";

export const SENSOR_ANGLES = Object.freeze([-90, -60, -30, -10, 0, 10, 30, 60, 90].map((d) => d * (Math.PI / 180)));
export const MAX_RANGE = 220.0;

/** Distance in pixels to the nearest wall along each ray, capped at MAX_RANGE. */
export function distances(car, wallSegments) {
  const out = new Float64Array(SENSOR_ANGLES.length);
  const [px, py] = car.position;
  SENSOR_ANGLES.forEach((angle, r) => {
    const world = car.heading + angle;
    const rx = Math.cos(world);
    const ry = Math.sin(world);
    let nearest = Infinity;
    for (const w of wallSegments) {
      const ox = w[2] - w[0];
      const oy = w[3] - w[1];
      const relx = w[0] - px;
      const rely = w[1] - py;
      const denom = rx * oy - ry * ox;
      const t = (relx * oy - rely * ox) / denom;
      const u = (relx * ry - rely * rx) / denom;
      if (Math.abs(denom) > 1e-12 && t >= 0.0 && u >= 0.0 && u <= 1.0 && t < nearest) nearest = t;
    }
    out[r] = Math.min(nearest, MAX_RANGE);
  });
  return out;
}

/** Where each ray ends, for drawing. */
export function hitPoints(car, wallSegments) {
  const d = distances(car, wallSegments);
  return SENSOR_ANGLES.map((angle, r) => [
    car.position[0] + Math.cos(car.heading + angle) * d[r],
    car.position[1] + Math.sin(car.heading + angle) * d[r],
  ]);
}

/** The network input: 9 readings then speed as a fraction of top speed, rounded to float32 like Python. */
export function observe(car, wallSegments) {
  const d = distances(car, wallSegments);
  const out = new Float64Array(SENSOR_ANGLES.length + 1);
  for (let r = 0; r < d.length; r++) out[r] = Math.fround(d[r] / MAX_RANGE);
  out[d.length] = Math.fround(car.speed / CAR.maxSpeed);
  return out;
}
