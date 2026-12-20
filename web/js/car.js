// Port of sim/car.py: a top-down arcade car in pixels and seconds, stepped at 60 Hz.
// throttle +1 full gas, -1 full brake (then reverse once stopped); steer +1 right, -1 left (y points down).

export const DT = 1.0 / 60.0;

export const CAR = Object.freeze({
  length: 20.0,
  width: 10.0,
  maxSpeed: 260.0,
  maxReverse: 60.0,
  accel: 220.0,
  brake: 420.0,
  rollingDrag: 90.0,
  maxTurnRate: 3.4,
  fullTurnSpeed: 60.0,
});

const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const sign = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);

/** New speed for one car. Throttle must already be clipped to [-1, 1]. */
export function nextSpeed(speed, throttle, dt = DT) {
  let v;
  if (throttle > 0 && speed >= 0) v = speed + CAR.accel * throttle * dt;
  else if (throttle > 0) v = Math.min(speed + CAR.brake * throttle * dt, 0.0);
  else if (throttle < 0 && speed > 0) v = Math.max(speed + CAR.brake * throttle * dt, 0.0);
  else if (throttle < 0) v = speed + CAR.accel * throttle * dt;
  else v = sign(speed) * Math.max(Math.abs(speed) - CAR.rollingDrag * dt, 0.0);
  return clip(v, -CAR.maxReverse, CAR.maxSpeed);
}

/** Heading change per second. Grip fades out near zero speed and flips when reversing. */
export function turnRate(speed, steer) {
  const grip = Math.min(Math.abs(speed) / CAR.fullTurnSpeed, 1.0);
  return steer * CAR.maxTurnRate * grip * sign(speed);
}

/** NumPy's (angle + pi) % (2 pi) - pi, with Python's floored modulo. */
export function wrapAngle(angle) {
  const period = 2 * Math.PI;
  let m = (angle + Math.PI) % period;
  if (m !== 0 && m < 0) m += period;
  return m - Math.PI;
}

export class Car {
  constructor(position, heading, speed = 0.0) {
    this.position = [Number(position[0]), Number(position[1])];
    this.heading = Number(heading);
    this.speed = Number(speed);
  }

  get direction() {
    return [Math.cos(this.heading), Math.sin(this.heading)];
  }

  step(throttle, steer, dt = DT) {
    throttle = clip(Number(throttle), -1.0, 1.0);
    steer = clip(Number(steer), -1.0, 1.0);
    this.speed = nextSpeed(this.speed, throttle, dt);
    this.heading = wrapAngle(this.heading + turnRate(this.speed, steer) * dt);
    const [dx, dy] = this.direction;
    this.position = [this.position[0] + dx * this.speed * dt, this.position[1] + dy * this.speed * dt];
  }

  /** Body rectangle: front-left, front-right, back-right, back-left. */
  corners() {
    const [cx, cy] = this.direction;
    const [sx, sy] = [-cy, cx];
    const fx = cx * (CAR.length / 2);
    const fy = cy * (CAR.length / 2);
    const hx = sx * (CAR.width / 2);
    const hy = sy * (CAR.width / 2);
    const [px, py] = this.position;
    return [
      [px + fx - hx, py + fy - hy],
      [px + fx + hx, py + fy + hy],
      [px - fx + hx, py - fy + hy],
      [px - fx - hx, py - fy - hy],
    ];
  }

  /** The four body edges as [x1, y1, x2, y2]. */
  bodySegments() {
    const c = this.corners();
    return c.map((p, i) => [p[0], p[1], c[(i + 1) % 4][0], c[(i + 1) % 4][1]]);
  }
}
