// Freehand strokes become tracks; tracks round-trip through share links; bad links are rejected.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { WORLD, decodeTrack, encodeTrack, strokeToTrack } from "../../web/js/draw.js";
import { Track } from "../../web/js/track.js";

const LONGER = "draw a longer track";
const FOLD = "road folds over itself, try wider curves or a narrower road";

function circle(radius, n = 200, cx = 550, cy = 375) {
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const a = (2 * Math.PI * i) / n;
    pts.push([cx + radius * Math.cos(a), cy + radius * Math.sin(a)]);
  }
  return pts;
}

test("a full circle stroke closes into a loop", () => {
  const { track, error } = strokeToTrack(circle(300), 70);
  assert.equal(error, null);
  assert.equal(track.closed, true);
  assert.equal(track.selfIntersects(), false);
});

test("a loop drawn slightly past its start still closes cleanly", () => {
  for (const overshoot of [0.05, 0.1, 0.13]) {
    const pts = [];
    const n = 200;
    for (let i = 0; i <= n; i++) {
      const a = ((2 * Math.PI + overshoot) * i) / n;
      pts.push([550 + 300 * Math.cos(a), 375 + 300 * Math.sin(a)]);
    }
    const { track, error } = strokeToTrack(pts, 70);
    assert.equal(error, null, `overshoot ${overshoot} rad`);
    assert.equal(track.closed, true);
  }
});

test("a loop drawn well past its start (ending ~75 px away) still closes", () => {
  const pts = [];
  for (let i = 0; i <= 200; i++) {
    const a = ((2 * Math.PI + 0.25) * i) / 200;
    pts.push([550 + 300 * Math.cos(a), 375 + 300 * Math.sin(a)]);
  }
  const { track, error } = strokeToTrack(pts, 70);
  assert.equal(error, null);
  assert.equal(track.closed, true);
});

test("a stroke that only passes near its start early on stays open", () => {
  // a hook: starts, curls back close to the start after a short distance, then heads far away
  const pts = [[500, 400], [560, 400], [560, 440], [505, 425]];
  for (let x = 505; x >= 100; x -= 10) pts.push([x, 425 + (505 - x) * 0.3]);
  const { track } = strokeToTrack(pts, 40);
  assert.equal(track.closed, false);
});

test("a loop that stops just short of its start closes cleanly", () => {
  const pts = circle(300).slice(0, 197); // stops about 38 px before the start
  const { track, error } = strokeToTrack(pts, 70);
  assert.equal(error, null);
  assert.equal(track.closed, true);
});

test("closed-loop control points are about 60 px apart", () => {
  const { track } = strokeToTrack(circle(300), 70);
  const cp = track.controlPoints;
  for (let i = 0; i < cp.length; i++) {
    const [a, b] = [cp[i], cp[(i + 1) % cp.length]];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    assert.ok(Math.abs(d - 60) <= 1, `gap ${i}: ${d}`);
  }
});

test("a C-shaped stroke stays an open track", () => {
  const c = circle(250).slice(0, 150); // three quarters of a circle
  const { track, error } = strokeToTrack(c, 70);
  assert.equal(error, null);
  assert.equal(track.closed, false);
  assert.ok(track.controlPoints.length >= 2);
});

test("a single click or a short stroke asks for a longer track", () => {
  for (const stroke of [[[100, 100]], [[100, 100], [100, 100]], [[100, 100], [150, 100]], []]) {
    const { track, error } = strokeToTrack(stroke, 70);
    assert.equal(track, null);
    assert.equal(error, LONGER);
  }
});

test("a figure-eight stroke is reported as folding over itself", () => {
  const pts = [];
  for (let i = 0; i <= 300; i++) {
    const t = (2 * Math.PI * i) / 300;
    pts.push([550 + 350 * Math.sin(t), 375 + 200 * Math.sin(2 * t)]);
  }
  const { track, error } = strokeToTrack(pts, 70);
  assert.equal(error, FOLD);
  assert.ok(track instanceof Track, "the track is still returned so it can be drawn in red");
});

test("points outside the world are clamped to its edges", () => {
  const { track } = strokeToTrack(circle(500), 70);
  for (const [x, y] of track.controlPoints) {
    assert.ok(x >= 0 && x <= WORLD.width && y >= 0 && y <= WORLD.height, `${x},${y}`);
  }
});

test("share links round-trip the points, width and loop flag", () => {
  const { track } = strokeToTrack(circle(280), 95);
  const back = decodeTrack(encodeTrack(track));
  assert.ok(back);
  assert.equal(back.width, 95);
  assert.equal(back.closed, true);
  assert.equal(back.controlPoints.length, track.controlPoints.length);
  back.controlPoints.forEach(([x, y], i) => {
    assert.ok(Math.abs(x - track.controlPoints[i][0]) <= 1 && Math.abs(y - track.controlPoints[i][1]) <= 1);
  });
  assert.match(encodeTrack(track), /^[A-Za-z0-9_-]+$/, "URL-safe");
});

test("broken, truncated or foreign links decode to null", () => {
  const good = encodeTrack(strokeToTrack(circle(280), 70).track);
  const raw = Buffer.from("w70;c1;1,2", "utf8").toString("base64url");
  for (const bad of ["", "garbage", "!!!", good.slice(0, Math.floor(good.length / 2)), good.slice(0, -3), raw, good + "x", null, undefined]) {
    assert.equal(decodeTrack(bad), null, `should reject ${String(bad).slice(0, 20)}`);
  }
});

test("every sample and random track is exactly the same track after sharing", () => {
  const data = JSON.parse(readFileSync(new URL("../../web/data/tracks.json", import.meta.url), "utf8"));
  for (const row of [...data.samples, ...data.bank]) {
    const original = Track.fromDict(row.track);
    const shared = decodeTrack(encodeTrack(original));
    const name = row.name ?? row.seed;
    assert.deepEqual(shared.controlPoints, original.controlPoints, `${name}: points`);
    assert.equal(shared.width, original.width, `${name}: width`);
    assert.equal(shared.selfIntersects(), original.selfIntersects(), `${name}: fold check`);
  }
});

test("a drawn track is exactly the same track after sharing", () => {
  const { track } = strokeToTrack(circle(283.37), 70);
  assert.deepEqual(decodeTrack(encodeTrack(track)).controlPoints, track.controlPoints);
});

test("links made before fractions were stored still open", () => {
  const old = "dzgwO2MxOzkzMCwzNzU7OTI2LDQzNTs5MTQsNDkzOzg4OSw1NDc7ODQ1LDU4Njs3ODYsNTk2OzcyNyw1ODk7NjY5LDU3ODs2MTAsNTY4OzU1MCw1NjU7NDkwLDU2ODs0MzEsNTc4OzM3Myw1ODk7MzE0LDU5NjsyNTUsNTg2OzIxMSw1NDc7MTg2LDQ5MzsxNzQsNDM1OzE3MCwzNzU7MTc0LDMxNTsxODYsMjU3OzIxMSwyMDM7MjU1LDE2NDszMTQsMTU0OzM3MywxNjE7NDMxLDE3Mjs0OTAsMTgyOzU1MCwxODU7NjEwLDE4Mjs2NjksMTcyOzcyNywxNjE7Nzg2LDE1NDs4NDUsMTY0Ozg4OSwyMDM7OTE0LDI1Nzs5MjYsMzE1fGt1eXFmOQ";
  const track = decodeTrack(old);
  assert.equal(track.width, 80);
  assert.deepEqual(track.controlPoints[0], [930, 375]);
});

test("a well-formed link to a track with no length is rejected", () => {
  const spot = (n, closed) => encodeTrack(new Track(Array.from({ length: n }, () => [300, 300]), 70, closed));
  assert.equal(decodeTrack(spot(2, false)), null);
  assert.equal(decodeTrack(spot(4, true)), null);
});
