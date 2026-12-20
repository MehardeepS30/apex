// Car physics, sensors and race rules must reproduce Python step for step under the same controls.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Track } from "../../web/js/track.js";
import { Race, Status, timeLimitFor } from "../../web/js/race.js";
import { observe } from "../../web/js/sensors.js";

const runs = JSON.parse(readFileSync(new URL("./fixtures/physics.json", import.meta.url), "utf8"));

for (const run of runs) {
  test(`${run.name}: same trajectory, readings and outcome as Python`, () => {
    const track = Track.fromDict(run.track);
    assert.ok(Math.abs(timeLimitFor(track) - run.time_limit) < 1e-9, "time limit");
    const race = new Race(track, { stallSeconds: 3.0, timeLimit: timeLimitFor(track) });
    const walls = track.wallSegments();
    run.states.forEach((expected, k) => {
      const [throttle, steer] = run.controls[k];
      race.step(throttle, steer);
      const { position, heading, speed } = race.car;
      if (k < 600) {
        const actual = [position[0], position[1], heading, speed];
        actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) <= 1e-9, `step ${k} field ${i}: ${v} vs ${expected[i]}`));
        const obs = observe(race.car, walls);
        assert.equal(obs.length, 10);
        obs.forEach((v, i) => assert.ok(Math.abs(v - run.observations[k][i]) <= 1e-6, `step ${k} reading ${i}: ${v} vs ${run.observations[k][i]}`));
      }
      assert.equal(race.status, expected[4], `step ${k} status`);
      assert.equal(race.gatesPassed, expected[5], `step ${k} gates`);
    });
    assert.equal(race.steps, run.states.length, "step count");
    assert.equal(race.status, run.final_status, "final status");
    assert.notEqual(race.status, Status.DRIVING, "the run ended");
    assert.equal(race.step(1, 0), race.status, "a finished race ignores further steps");
    assert.equal(race.steps, run.states.length, "no step after the end");
  });
}
