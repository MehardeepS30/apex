// Port of sim/race.py: one car on one track, with crashes, ordered checkpoints, finish and time limits.
// Gate 0 is the start line; the car starts just past it, so the first target is gate 1.
// An open track finishes at its last gate; a loop finishes by crossing gate 0 after all the others.
import { CAR, Car, DT } from "./car.js";
import { segmentsIntersect } from "./geometry.js";

export const Status = Object.freeze({ DRIVING: "driving", CRASHED: "crashed", FINISHED: "finished", STALLED: "stalled" });

export const MIN_TIME_LIMIT = 15.0;
export const PX_PER_SECOND_ALLOWED = 45.0;

/** evaluation/benchmark.py: every track gets a time limit from its length. */
export function timeLimitFor(track) {
  return Math.max(MIN_TIME_LIMIT, track.length / PX_PER_SECOND_ALLOWED);
}

export class Race {
  constructor(track, { stallSeconds = 3.0, timeLimit = null, dt = DT } = {}) {
    if (CAR.maxSpeed * dt >= CAR.width) throw new Error("car could tunnel through a wall in one step");
    this.track = track;
    this.stallSeconds = stallSeconds;
    this.timeLimit = timeLimit;
    this.dt = dt;
    this.gates = track.checkpoints();
    const order = [];
    for (let i = 1; i < this.gates.length; i++) order.push(i);
    this.targets = track.closed ? [...order, 0] : order;
    this.walls = track.wallSegments();
    this.reset();
  }

  reset() {
    const { position, heading } = this.track.startPose();
    this.car = new Car(position, heading);
    this.status = Status.DRIVING;
    this.gatesPassed = 0;
    this.steps = 0;
    this.stepsSinceProgress = 0;
  }

  get done() {
    return this.status !== Status.DRIVING;
  }

  get totalGates() {
    return this.targets.length;
  }

  get nextGate() {
    return this.gatesPassed < this.totalGates ? this.targets[this.gatesPassed] : null;
  }

  get progress() {
    return this.gatesPassed / this.totalGates;
  }

  get elapsed() {
    return this.steps * this.dt;
  }

  step(throttle, steer) {
    if (this.done) return this.status;
    const previous = this.car.position.slice();
    this.car.step(throttle, steer, this.dt);
    this.steps += 1;
    this.stepsSinceProgress += 1;
    if (this._hitWall()) {
      this.status = Status.CRASHED;
      this.car.speed = 0.0;
      return this.status;
    }
    if (this._crossedNextGate(previous, this.car.position)) {
      this.gatesPassed += 1;
      this.stepsSinceProgress = 0;
      if (this.gatesPassed === this.totalGates) {
        this.status = Status.FINISHED;
        return this.status;
      }
    }
    if (this._outOfTime()) this.status = Status.STALLED;
    return this.status;
  }

  _hitWall() {
    const body = this.car.bodySegments();
    for (const edge of body) for (const wall of this.walls) if (segmentsIntersect(edge, wall)) return true;
    return false;
  }

  _crossedNextGate(start, end) {
    return segmentsIntersect([start[0], start[1], end[0], end[1]], this.gates[this.nextGate]);
  }

  _outOfTime() {
    const stalled = this.stallSeconds !== null && this.stepsSinceProgress * this.dt >= this.stallSeconds;
    const expired = this.timeLimit !== null && this.elapsed >= this.timeLimit;
    return stalled || expired;
  }
}
