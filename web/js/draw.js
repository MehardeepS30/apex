// Freehand strokes to tracks, and tracks to share links (and back).
import { resample } from "./geometry.js";
import { Track } from "./track.js";

export const WORLD = Object.freeze({ width: 1100, height: 750 });
export const CLOSE_DISTANCE = 40; // a stroke ending this close to its start becomes a loop
export const CONTROL_SPACING = 60; // the generator's control-point spacing, so the spline stays clean
export const MIN_STROKE = 100;
export const MESSAGES = Object.freeze({
  longer: "draw a longer track",
  fold: "road folds over itself, try wider curves or a narrower road",
});

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/** Turn mouse or touch points into a track. Returns {track, error}; a folded track is returned with its error. */
export function strokeToTrack(points, width) {
  const pts = (points ?? [])
    .filter((p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]))
    .map(([x, y]) => [clamp(x, 0, WORLD.width), clamp(y, 0, WORLD.height)]);
  let length = 0;
  for (let i = 1; i < pts.length; i++) length += dist(pts[i - 1], pts[i]);
  if (pts.length < 2 || length < MIN_STROKE) return { track: null, error: MESSAGES.longer };
  const closed = dist(pts[0], pts[pts.length - 1]) <= CLOSE_DISTANCE;
  const controls = resample(pts, CONTROL_SPACING, closed);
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

/** Pack a track into URL-safe text: "w<width>;c<0|1>;x,y;x,y…|<checksum>", base64url-encoded. */
export function encodeTrack(track) {
  const points = track.controlPoints.map(([x, y]) => `${Math.round(x)},${Math.round(y)}`).join(";");
  const payload = `w${Math.round(track.width)};c${track.closed ? 1 : 0};${points}`;
  return toBase64Url(`${payload}|${checksum(payload)}`);
}

const PAYLOAD = /^(w(\d{1,3});c([01])((?:;-?\d{1,5},-?\d{1,5})+))\|([0-9a-z]{1,7})$/;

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
    if (width < 10 || width > 400 || !inWorld || points.length < (closed ? 3 : 2)) return null;
    return new Track(points, width, closed);
  } catch {
    return null;
  }
}
