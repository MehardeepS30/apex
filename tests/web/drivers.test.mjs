// The trained drivers, run by the browser Runner from their exported weights, must drive like Python.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Track } from "../../web/js/track.js";
import { Runner, makeDriver } from "../../web/js/drivers.js";

const runs = JSON.parse(readFileSync(new URL("./fixtures/drivers.json", import.meta.url), "utf8"));
const specs = {};
for (const name of new Set(runs.map((r) => r.driver))) {
  specs[name] = JSON.parse(readFileSync(new URL(`../../web/data/drivers/${name}.json`, import.meta.url), "utf8"));
}

for (const run of runs) {
  test(`${run.name}: browser run matches Python`, () => {
    const runner = new Runner(Track.fromDict(run.track), makeDriver(specs[run.driver]));
    let k = 0;
    while (!runner.done) {
      runner.step();
      if (k < run.states.length) {
        const expected = run.states[k];
        const { position, heading, speed } = runner.race.car;
        [position[0], position[1], heading, speed].forEach((v, i) =>
          assert.ok(Math.abs(v - expected[i]) <= 1e-6, `step ${k} field ${i}: ${v} vs ${expected[i]}`),
        );
        assert.equal(runner.race.status, expected[4], `step ${k} status`);
      }
      k += 1;
      assert.ok(k <= run.steps + 1, "ran past the Python step count");
    }
    assert.equal(runner.race.steps, run.steps, "step count");
    assert.equal(runner.race.status, run.final_status, "final status");
    assert.equal(runner.race.gatesPassed, run.final_gates, "gates passed");
    assert.equal(runner.trail.length, run.steps + 1, "trail has the start plus one point per step");
    runner.step();
    assert.equal(runner.race.steps, run.steps, "step() after the end does nothing");
  });
}

test("makeDriver rejects an unknown kind", () => {
  assert.throws(() => makeDriver({ kind: "nope" }), /unknown driver kind/);
});
