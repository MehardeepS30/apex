// The browser Track must derive exactly what sim/track.py derives from the same control points.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Track } from "../../web/js/track.js";

const fixtures = JSON.parse(readFileSync(new URL("./fixtures/tracks.json", import.meta.url), "utf8"));

export function assertClose(actual, expected, tol, label) {
  if (Array.isArray(expected) || ArrayBuffer.isView(expected)) {
    assert.equal(actual.length, expected.length, `${label}: length ${actual.length} vs ${expected.length}`);
    for (let i = 0; i < expected.length; i++) assertClose(actual[i], expected[i], tol, `${label}[${i}]`);
    return;
  }
  assert.ok(Number.isFinite(actual), `${label}: not a finite number (${actual})`);
  assert.ok(Math.abs(actual - expected) <= tol, `${label}: ${actual} vs ${expected}`);
}

for (const f of fixtures) {
  test(`track ${f.name} derives the same geometry as Python`, () => {
    const track = Track.fromDict(f.track);
    assertClose(track.centerline, f.centerline, 1e-9, "centerline");
    assertClose(track.walls.left, f.left, 1e-9, "left wall");
    assertClose(track.walls.right, f.right, 1e-9, "right wall");
    assertClose(track.wallSegments(), f.wall_segments, 1e-9, "wall segments");
    assertClose(track.checkpoints(), f.checkpoints, 1e-9, "checkpoints");
    const start = track.startPose();
    assertClose(start.position, f.start.position, 1e-9, "start position");
    assertClose(start.heading, f.start.heading, 1e-9, "start heading");
    assertClose(track.length, f.length, 1e-6, "length");
    assert.equal(track.selfIntersects(), f.self_intersects, "selfIntersects");
  });
}

test("toDict round-trips through fromDict", () => {
  const original = Track.fromDict(fixtures[0].track);
  const copy = Track.fromDict(original.toDict());
  assertClose(copy.controlPoints, original.controlPoints, 0, "control points");
  assert.equal(copy.width, original.width);
  assert.equal(copy.closed, original.closed);
});
