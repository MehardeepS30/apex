// Freehand strokes to tracks, and tracks to share links (and back).
import { resample } from "./geometry.js";
import { Track } from "./track.js";

export const WORLD = Object.freeze({ width: 1100, height: 750 });
export const CLOSE_DISTANCE = 40; // a stroke whose second half comes this close to its start becomes a loop
export const CONTROL_SPACING = 60; // the generator's control-point spacing, so the spline stays clean
export const MIN_STROKE = 100;
export const MESSAGES = Object.freeze({
  longer: "draw a longer track",
  fold: "road folds over itself, try wider curves or a narrower road",
});

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/**
 * Is the stroke a loop? People finish a loop by drawing back to the start, often a little past it.
 * If any point in the second half of the stroke comes within CLOSE_DISTANCE of the start, it's a loop,
 * cut where it comes closest, so the seam doesn't double back over the beginning of the road.
 */
function closeLoop(pts) {
  const arc = [0];
  for (let i = 1; i < pts.length; i++) arc.push(arc[i - 1] + dist(pts[i - 1], pts[i]));
  const total = arc[arc.length - 1];
  let best = -1;
  let bestDistance = Infinity;
  for (let j = pts.length - 1; j > 0 && arc[j] >= total / 2; j--) {
    const d = dist(pts[j], pts[0]);
    if (d < bestDistance) {
      bestDistance = d;
      best = j;
    }
  }
  return bestDistance <= CLOSE_DISTANCE ? { closed: true, points: pts.slice(0, best + 1) } : { closed: false, points: pts };
}

/** Turn mouse or touch points into a track. Returns {track, error}; a folded track is returned with its error. */
export function strokeToTrack(points, width) {
  const pts = (points ?? [])
    .filter((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))
    .map(([x, y]) => [clamp(x, 0, WORLD.width), clamp(y, 0, WORLD.height)]);
  let length = 0;
  for (let i = 1; i < pts.length; i++) length += dist(pts[i - 1], pts[i]);
  if (pts.length < 2 || length < MIN_STROKE) return { track: null, error: MESSAGES.longer };
  const loop = closeLoop(pts);
  const closed = loop.closed;
  // Whole hundredths of a pixel, the precision links and track files carry, so a shared track is the same track.
  const controls = resample(loop.points, CONTROL_SPACING, closed).map((p) => p.map((v) => Math.round(v * 100) / 100));
  if (controls.length < (closed ? 3 : 2)) return { track: null, error: MESSAGES.longer };
  const track = new Track(controls, width, closed);
  return { track, error: track.selfIntersects() ? MESSAGES.fold : null };
}

/** 32-bit FNV-1a, so a cut-off or edited link is rejected instead of decoding to a different track. */
function checksum(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(36);
}

const toBase64Url = (text) => btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");

/** Pack a track, without losing precision, into URL-safe text: "w<width>;c<0|1>;x,y;x,y…|<checksum>", base64url-encoded. */
export function encodeTrack(track) {
  const points = track.controlPoints.map(([x, y]) => `${Math.round(x * 100) / 100},${Math.round(y * 100) / 100}`).join(";");
  const payload = `w${track.width};c${track.closed ? 1 : 0};${points}`;
  return toBase64Url(`${payload}|${checksum(payload)}`);
}

const NUMBER = String.raw`-?\d{1,5}(?:\.\d{1,2})?`; // whole pixels in older links
const PAYLOAD = new RegExp(String.raw`^(w(\d{1,3}(?:\.\d{1,17})?);c([01])((?:;${NUMBER},${NUMBER})+))\|([0-9a-z]{1,7})$`);
const MAX_LINK_POINTS = 500;

/** The track in a share link, or null for anything malformed, truncated or out of range. */
export function decodeTrack(text) {
  try {
    if (typeof text !== "string" || !/^[A-Za-z0-9_-]+$/.test(text)) return null;
    const b64 = text.replace(/-/g, "+").replace(/_/g, "/");
    const match = PAYLOAD.exec(atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4)));
    if (!match || checksum(match[1]) !== match[5]) return null;
    const width = Number(match[2]);
    const closed = match[3] === "1";
    const points = match[4].slice(1).split(";").map((pair) => pair.split(",").map(Number));
    const inWorld = points.every(([x, y]) => x >= -200 && x <= WORLD.width + 200 && y >= -200 && y <= WORLD.height + 200);
    if (width < 10 || width > 400 || !inWorld || points.length < (closed ? 3 : 2) || points.length > MAX_LINK_POINTS) return null;
    const track = new Track(points, width, closed);
    return track.length >= MIN_STROKE ? track : null;
  } catch {
    return null;
  }
}
