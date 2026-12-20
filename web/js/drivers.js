// The trained drivers, from weights exported by tools/export_web_assets.py, and a Runner that drives one car.
//   "tanh": a neuroevolution network (evo/network.py), deciding every physics step.
//   "mlp":  the PPO sensor policy (64-64 tanh, linear head, clipped), holding each action for 4 physics steps.
import { Race, timeLimitFor } from "./race.js";
import { observe } from "./sensors.js";

const clip1 = (v) => Math.min(Math.max(v, -1), 1);

/** evo/network.py forward pass: tanh on every layer; the genome is per layer weights (in x out) then biases. */
export function tanhNetwork(spec) {
  const layers = [];
  let at = 0;
  for (let l = 0; l + 1 < spec.sizes.length; l++) {
    const nIn = spec.sizes[l];
    const nOut = spec.sizes[l + 1];
    const weights = spec.genome.slice(at, at + nIn * nOut);
    at += nIn * nOut;
    const biases = spec.genome.slice(at, at + nOut);
    at += nOut;
    layers.push({ nIn, nOut, weights, biases });
  }
  return (obs) => {
    let x = Array.from(obs);
    for (const { nIn, nOut, weights, biases } of layers) {
      const y = new Array(nOut);
      for (let o = 0; o < nOut; o++) {
        let sum = 0;
        for (let i = 0; i < nIn; i++) sum += x[i] * weights[i * nOut + o];
        y[o] = Math.tanh(sum + biases[o]);
      }
      x = y;
    }
    return x;
  };
}

/** SB3 MlpPolicy, deterministic: tanh hidden layers, linear action head, clipped to the action box. */
export function mlpPolicy(spec) {
  const dense = (layer, x) =>
    layer.weight.map((row, o) => {
      let sum = 0;
      for (let i = 0; i < row.length; i++) sum += row[i] * x[i];
      return sum + layer.bias[o];
    });
  return (obs) => {
    let x = Array.from(obs);
    for (const layer of spec.hidden) x = dense(layer, x).map(Math.tanh);
    return dense(spec.action, x).map(clip1);
  };
}

export function makeDriver(spec) {
  const build = { tanh: tanhNetwork, mlp: mlpPolicy }[spec.kind];
  if (!build) throw new Error(`unknown driver kind: ${spec.kind}`);
  return { id: spec.id ?? spec.kind, label: spec.label ?? spec.kind, actionRepeat: spec.actionRepeat ?? 1, act: build(spec) };
}

export const DRIVER_IDS = ["stage3_hairpin", "stage3_loops", "ppo_sensors"];

/** Fetch and build every driver. baseUrl is the folder holding <id>.json. */
export async function loadDrivers(baseUrl, ids = DRIVER_IDS) {
  return Promise.all(
    ids.map(async (id) => {
      const response = await fetch(`${baseUrl}/${id}.json`);
      if (!response.ok) throw new Error(`could not load driver ${id}: ${response.status}`);
      return makeDriver({ id, ...(await response.json()) });
    }),
  );
}

/** One driver on one track, with the benchmark's rules (stall after 3 s, time limit from length). */
export class Runner {
  constructor(track, driver) {
    this.driver = driver;
    this.race = new Race(track, { stallSeconds: 3.0, timeLimit: timeLimitFor(track) });
    this.action = [0, 0];
    this.trail = [this.race.car.position.slice()];
  }

  get done() {
    return this.race.done;
  }

  step() {
    if (this.race.done) return this.race.status;
    if (this.race.steps % this.driver.actionRepeat === 0) {
      this.action = this.driver.act(observe(this.race.car, this.race.walls));
    }
    const status = this.race.step(this.action[0], this.action[1]);
    this.trail.push(this.race.car.position.slice());
    return status;
  }
}
