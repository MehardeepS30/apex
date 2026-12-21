// The playground: draw or pick a track, then watch the trained drivers race it.
import { Track } from "./track.js";
import { Runner, loadDrivers } from "./drivers.js";
import { Status } from "./race.js";
import { hitPoints } from "./sensors.js";
import { CAR } from "./car.js";
import { MESSAGES, WORLD, decodeTrack, encodeTrack, strokeToTrack } from "./draw.js";
import { sketchLine } from "./sketch.js";

const COLORS = { stage3_hairpin: "#e4572e", stage3_loops: "#e8a33d", ppo_sensors: "#2e86ab" };
const INK = "#1f2a44";
const RED = "#d64933";
const MAX_STEPS_PER_FRAME = 32;

const $ = (id) => document.getElementById(id);
const canvas = $("track");
const ctx = canvas.getContext("2d");
const ui = {
  samples: $("samples"),
  random: $("random"),
  width: $("width"),
  widthValue: $("width-value"),
  driver: $("driver"),
  go: $("go"),
  share: $("share"),
  message: $("message"),
  board: $("leaderboard").querySelector("tbody"),
  speeds: [...document.querySelectorAll("[data-speed]")],
};

const state = {
  drivers: [],
  samples: [],
  bank: [],
  track: null,
  trusted: true,
  error: null,
  label: "",
  stroke: null,
  pointer: null,
  runners: [],
  running: false,
  finished: false,
  speed: 1,
  acc: 0,
  last: 0,
  raf: 0,
  seed: 1,
};

// ---------- messages and controls ----------

function say(text, isError = false) {
  ui.message.textContent = text;
  ui.message.classList.toggle("error", isError);
}

function refreshControls() {
  const ready = state.drivers.length > 0 && state.track && !state.error;
  ui.go.disabled = !ready;
  ui.go.textContent = state.running ? "■ stop" : state.finished ? "⟲ again" : "▶ go";
  ui.share.disabled = !state.track;
}

// ---------- tracks ----------

function setTrack(track, { trusted, label, keepMessage = false, fromLink = false }) {
  stopRace();
  // The address bar must never point at a track that's no longer on the paper.
  if (!fromLink && location.hash) history.replaceState(null, "", location.pathname + location.search);
  state.track = track;
  state.trusted = trusted;
  state.label = label;
  state.seed = (state.seed * 7919 + 1) % 100003;
  state.error = !trusted && track.selfIntersects() ? MESSAGES.fold : null;
  state.runners = [];
  state.finished = false;
  ui.width.value = String(Math.round(track.width));
  ui.widthValue.textContent = String(Math.round(track.width));
  if (!keepMessage) say(state.error ?? `${label}: press go`, Boolean(state.error));
  refreshControls();
  updateBoard();
  render();
}

function randomTrack() {
  const row = state.bank[Math.floor(Math.random() * state.bank.length)];
  ui.samples.value = "";
  setTrack(Track.fromDict(row.track), { trusted: true, label: `random ${row.kind} (seed ${row.seed})` });
}

// ---------- drawing ----------

function toWorld(event) {
  const rect = canvas.getBoundingClientRect();
  return [((event.clientX - rect.left) * WORLD.width) / rect.width, ((event.clientY - rect.top) * WORLD.height) / rect.height];
}

canvas.addEventListener("pointerdown", (event) => {
  if (state.stroke || !event.isPrimary || event.button !== 0) return; // one finger or the main button draws
  stopRace();
  state.pointer = event.pointerId;
  state.stroke = [toWorld(event)];
  try {
    canvas.setPointerCapture(event.pointerId); // keep the stroke going if the pointer leaves the canvas
  } catch {
    // some browsers refuse capture for synthetic or already-released pointers; drawing still works
  }
  say("drawing… end near the start for a loop");
  render();
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.stroke || event.pointerId !== state.pointer) return;
  const p = toWorld(event);
  const last = state.stroke[state.stroke.length - 1];
  if (Math.hypot(p[0] - last[0], p[1] - last[1]) >= 3) {
    state.stroke.push(p);
    render();
  }
});

function endStroke(event) {
  if (!state.stroke || event.pointerId !== state.pointer) return;
  const stroke = state.stroke;
  state.stroke = null;
  const { track, error } = strokeToTrack(stroke, Number(ui.width.value));
  if (!track) {
    say(error, true);
    render();
    return;
  }
  ui.samples.value = "";
  setTrack(track, { trusted: false, label: track.closed ? "your loop" : "your track" });
}

canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);

// ---------- racing ----------

function selectedDrivers() {
  const id = ui.driver.value;
  return id === "all" ? state.drivers : state.drivers.filter((d) => d.id === id);
}

function startRace() {
  if (!state.track || state.error) return;
  state.runners = selectedDrivers().map((driver) => ({ driver, runner: new Runner(state.track, driver), color: COLORS[driver.id] ?? INK }));
  state.running = true;
  state.finished = false;
  state.acc = 0;
  state.last = performance.now();
  say(state.runners.length > 1 ? "and they're off" : `${state.runners[0].driver.label} is driving`);
  refreshControls();
  state.raf = requestAnimationFrame(frame);
}

function stopRace() {
  cancelAnimationFrame(state.raf);
  state.running = false;
  refreshControls();
}

function frame(now) {
  if (!state.running) return;
  state.acc += Math.min((now - state.last) / 1000, 0.1) * 60 * state.speed;
  state.last = now;
  const steps = Math.min(Math.floor(state.acc), MAX_STEPS_PER_FRAME);
  state.acc -= steps;
  for (let i = 0; i < steps; i++) for (const r of state.runners) r.runner.step();
  render();
  updateBoard();
  if (state.runners.every((r) => r.runner.done)) {
    state.running = false;
    state.finished = true;
    say(summary());
    refreshControls();
    return;
  }
  state.raf = requestAnimationFrame(frame);
}

function ranked() {
  return [...state.runners].sort((a, b) => {
    const fa = a.runner.race.status === Status.FINISHED;
    const fb = b.runner.race.status === Status.FINISHED;
    if (fa !== fb) return fa ? -1 : 1;
    if (fa) return a.runner.race.elapsed - b.runner.race.elapsed;
    return b.runner.race.progress - a.runner.race.progress;
  });
}

function summary() {
  const order = ranked();
  const winner = order[0];
  const race = winner.runner.race;
  if (race.status === Status.FINISHED) {
    return order.length > 1 ? `${winner.driver.label} wins in ${race.elapsed.toFixed(1)} s` : `finished in ${race.elapsed.toFixed(1)} s`;
  }
  return `nobody finished: best got ${Math.round(race.progress * 100)}% round`;
}

function updateBoard() {
  if (!state.runners.length) {
    ui.board.innerHTML = '<tr><td class="empty" colspan="5">press go to race</td></tr>';
    return;
  }
  ui.board.innerHTML = "";
  for (const r of ranked()) {
    const race = r.runner.race;
    const row = document.createElement("tr");
    const cells = [
      `<span class="swatch" style="--c:${r.color}"></span>`,
      r.driver.label,
      `<span class="status-${race.status}">${race.status}</span>`,
      `${Math.round(race.progress * 100)}%`,
      `${race.elapsed.toFixed(1)} s`,
    ];
    row.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
    ui.board.appendChild(row);
  }
}

// ---------- drawing the scene ----------

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round((rect.width * WORLD.height * dpr) / WORLD.width);
  render();
}

function paperGrid() {
  ctx.fillStyle = "#fffef9";
  ctx.fillRect(0, 0, WORLD.width, WORLD.height);
  ctx.strokeStyle = "#e9edf3";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= WORLD.width; x += 25) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, WORLD.height);
  }
  for (let y = 0; y <= WORLD.height; y += 25) {
    ctx.moveTo(0, y);
    ctx.lineTo(WORLD.width, y);
  }
  ctx.stroke();
}

function drawRoad(track) {
  const { left, right } = track.walls;
  ctx.fillStyle = state.error ? "rgba(214, 73, 51, 0.10)" : "rgba(31, 42, 68, 0.07)";
  ctx.beginPath();
  if (track.closed) {
    left.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    right.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill("evenodd");
  } else {
    [...left, ...[...right].reverse()].forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill();
  }
  ctx.strokeStyle = state.error ? RED : INK;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  sketchLine(ctx, left, { seed: state.seed, closed: track.closed });
  sketchLine(ctx, right, { seed: state.seed + 1, closed: track.closed });
  if (!track.closed) {
    sketchLine(ctx, [left[0], right[0]], { seed: state.seed + 2 });
    drawChequers(track.checkpoints()[track.checkpoints().length - 1]);
  }
  drawChequers(track.checkpoints()[0]);
}

function drawChequers(gate) {
  const [x1, y1, x2, y2] = gate;
  const len = Math.hypot(x2 - x1, y2 - y1);
  const ux = (x2 - x1) / len;
  const uy = (y2 - y1) / len;
  const size = 6;
  const cells = Math.max(2, Math.floor(len / size));
  for (let row = 0; row < 2; row++) {
    for (let i = 0; i < cells; i++) {
      ctx.fillStyle = (i + row) % 2 ? INK : "#fffef9";
      const sx = x1 + ux * i * (len / cells) - uy * row * size;
      const sy = y1 + uy * i * (len / cells) + ux * row * size;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + ux * (len / cells), sy + uy * (len / cells));
      ctx.lineTo(sx + ux * (len / cells) - uy * size, sy + uy * (len / cells) + ux * size);
      ctx.lineTo(sx - uy * size, sy + ux * size);
      ctx.closePath();
      ctx.fill();
    }
  }
}

function drawStroke(stroke) {
  ctx.strokeStyle = "rgba(31, 42, 68, 0.55)";
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  stroke.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  const [sx, sy] = stroke[0];
  ctx.strokeStyle = "rgba(214, 73, 51, 0.6)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.arc(sx, sy, 40, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawTrail(trail, color) {
  if (trail.length < 2) return;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = 2;
  ctx.beginPath();
  const start = Math.max(0, trail.length - 900);
  for (let i = start; i < trail.length; i += 2) {
    const [x, y] = trail[i];
    if (i === start) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function drawRays(runner) {
  const car = runner.race.car;
  ctx.strokeStyle = "rgba(214, 73, 51, 0.45)";
  ctx.lineWidth = 1;
  for (const [x, y] of hitPoints(car, runner.race.walls)) {
    ctx.beginPath();
    ctx.moveTo(car.position[0], car.position[1]);
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 2, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(214, 73, 51, 0.7)";
    ctx.fill();
  }
}

function drawCar(runner, color) {
  const { position, heading } = runner.race.car;
  ctx.save();
  ctx.translate(position[0], position[1]);
  ctx.rotate(heading);
  ctx.fillStyle = color;
  ctx.strokeStyle = INK;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(-CAR.length / 2, -CAR.width / 2, CAR.length, CAR.width, 3);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
  ctx.fillRect(CAR.length / 2 - 7, -CAR.width / 2 + 2, 3, CAR.width - 4);
  ctx.restore();
  const status = runner.race.status;
  if (status === Status.CRASHED) {
    ctx.strokeStyle = RED;
    ctx.lineWidth = 3;
    const [x, y] = position;
    ctx.beginPath();
    ctx.moveTo(x - 9, y - 9);
    ctx.lineTo(x + 9, y + 9);
    ctx.moveTo(x + 9, y - 9);
    ctx.lineTo(x - 9, y + 9);
    ctx.stroke();
  }
}

function render() {
  const scale = canvas.width / WORLD.width;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  paperGrid();
  if (state.track) drawRoad(state.track);
  for (const r of state.runners) drawTrail(r.runner.trail, r.color);
  const lead = ranked().find((r) => !r.runner.done);
  if (lead) drawRays(lead.runner);
  for (const r of state.runners) drawCar(r.runner, r.color);
  if (state.stroke) drawStroke(state.stroke);
}

// ---------- wiring ----------

ui.go.addEventListener("click", () => (state.running ? stopRace() : startRace()));
ui.random.addEventListener("click", randomTrack);
ui.samples.addEventListener("change", () => {
  const sample = state.samples.find((s) => s.name === ui.samples.value);
  if (sample) setTrack(Track.fromDict(sample.track), { trusted: true, label: sample.label });
});
ui.width.addEventListener("input", () => {
  ui.widthValue.textContent = ui.width.value;
  if (!state.track) return;
  const t = state.track;
  setTrack(new Track(t.controlPoints, Number(ui.width.value), t.closed), { trusted: false, label: state.label });
});
ui.driver.addEventListener("change", () => {
  state.finished = false;
  refreshControls();
});
for (const button of ui.speeds) {
  button.addEventListener("click", () => {
    state.speed = Number(button.dataset.speed);
    ui.speeds.forEach((b) => b.classList.toggle("on", b === button));
  });
}
ui.share.addEventListener("click", async () => {
  if (!state.track) return;
  const code = encodeTrack(state.track);
  history.replaceState(null, "", `#t=${code}`);
  const url = location.href;
  try {
    await navigator.clipboard.writeText(url);
    say("link copied: send it to a friend");
  } catch {
    say("link is in the address bar: copy it from there");
  }
});
window.addEventListener("resize", resize);

async function init() {
  try {
    const [drivers, tracks] = await Promise.all([
      loadDrivers("data/drivers"),
      fetch("data/tracks.json").then((r) => {
        if (!r.ok) throw new Error(`tracks: ${r.status}`);
        return r.json();
      }),
    ]);
    state.drivers = drivers;
    state.samples = tracks.samples;
    state.bank = tracks.bank;
  } catch (err) {
    say(`couldn't load the playground data (${err.message})`, true);
    return;
  }
  ui.samples.innerHTML = '<option value="">your drawing</option>' + state.samples.map((s) => `<option value="${s.name}">${s.label}</option>`).join("");
  ui.driver.innerHTML = '<option value="all">race all three</option>' + state.drivers.map((d) => `<option value="${d.id}">${d.label}</option>`).join("");
  resize();
  loadFromHash();
  // Pasting another share link into an open tab only changes the hash, which doesn't reload the page.
  window.addEventListener("hashchange", loadFromHash);
}

function loadFromHash() {
  const hash = location.hash.startsWith("#t=") ? location.hash.slice(3) : null;
  const shared = hash ? decodeTrack(hash) : null;
  if (shared) {
    // A shared sample is still the project's own track, so it skips the fold check like the original.
    const sample = state.samples.find((s) => encodeTrack(Track.fromDict(s.track)) === hash);
    ui.samples.value = sample?.name ?? "";
    setTrack(shared, { trusted: Boolean(sample), label: sample?.label ?? "shared track", fromLink: true });
    return;
  }
  const gp = state.samples.find((s) => s.name === "grand_prix") ?? state.samples[0];
  ui.samples.value = gp.name;
  setTrack(Track.fromDict(gp.track), { trusted: true, label: gp.label, keepMessage: Boolean(hash) });
  if (hash) say("couldn't read that track link, so here's the Grand Prix", true);
  else say("draw a track on the paper, or press go");
}

init();
