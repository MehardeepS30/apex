"""Export what the browser playground needs, and the fixtures that pin its port of sim/.

    python -m tools.export_web_assets all         everything below plus the track bank
    python -m tools.export_web_assets bank        sample tracks and random-track bank in web/data/tracks.json
    python -m tools.export_web_assets drivers     driver weights in web/data/drivers/
    python -m tools.export_web_assets fixtures    driver weights, then test fixtures in tests/web/fixtures/
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluation.benchmark import time_limit_for
from evo.network import Network, load_genome
from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks, track_from_seed
from sim.race import Race
from sim.sensors import Sensors, observe
from sim.track import Track

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "web" / "fixtures"
FIXTURE_TRACK_NAMES = ("grand_prix", "sample_loop", "hand_drawn", "his_editor_track", "loop_100049", "hairpin_300019")


def _rounded(track: Track) -> Track:
    """The track exactly as JSON carries it, so Python and the browser start from the same points."""
    return Track.from_dict(track.to_dict())


def fixture_tracks() -> dict[str, Track]:
    tracks = {name: Track.load(ROOT / "tracks" / f"{name}.json") for name in FIXTURE_TRACK_NAMES[:4]}
    loops = dict(zip(TEST_SEEDS, held_out_tracks(TEST_SEEDS)))
    pins = dict(zip(HAIRPIN_TEST_SEEDS, held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")))
    tracks["loop_100049"] = loops[100049]
    tracks["hairpin_300019"] = pins[300019]
    return {name: _rounded(tracks[name]) for name in FIXTURE_TRACK_NAMES}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")))


def export_track_fixtures(out: Path) -> None:
    rows = []
    for name, track in fixture_tracks().items():
        left, right = track.walls
        position, heading = track.start_pose()
        rows.append(
            {
                "name": name,
                "track": track.to_dict(),
                "centerline": track.centerline.tolist(),
                "left": left.tolist(),
                "right": right.tolist(),
                "wall_segments": track.wall_segments().tolist(),
                "checkpoints": track.checkpoints().tolist(),
                "start": {"position": position.tolist(), "heading": heading},
                "length": track.length,
                "self_intersects": track.self_intersects(),
            }
        )
    _write(out, rows)


def scripted_controls(k: int) -> tuple[float, float]:
    """Deterministic wiggly driving for physics fixtures: throttle and steer at step k."""
    return 0.8 + 0.2 * math.sin(k / 40), 0.6 * math.sin(k / 25)


def coasting_controls(k: int) -> tuple[float, float]:
    """No throttle at all, so the race ends by the 3 s stall rule."""
    return 0.0, 0.0


def centerline_controls(race: Race) -> tuple[float, float]:
    """The repo's hand-written test driver: laps a track, so fixtures cover gates and the finish."""
    from tests.driving import follow_centerline

    return follow_centerline(race)


def _run_race(track: Track, controls, closed_loop: bool = False) -> dict:
    race = Race(track, stall_seconds=3.0, time_limit=time_limit_for(track))
    sensors = Sensors()
    walls = track.wall_segments()
    rows, inputs, readings = [], [], []
    k = 0
    while not race.done:
        throttle, steer = controls(race) if closed_loop else controls(k)
        race.step(throttle, steer)
        car = race.car
        inputs.append([throttle, steer])
        rows.append([float(car.position[0]), float(car.position[1]), car.heading, car.speed, race.status.value, race.gates_passed])
        readings.append(observe(car, walls, sensors).astype(float).tolist())
        k += 1
    return {"controls": inputs, "states": rows, "observations": readings, "final_status": race.status.value}


def export_physics_fixtures(out: Path) -> None:
    tracks = fixture_tracks()
    cases = [
        ("grand_prix scripted", "grand_prix", scripted_controls, False),
        ("hand_drawn scripted", "hand_drawn", scripted_controls, False),
        ("grand_prix coasting", "grand_prix", coasting_controls, False),
        ("sample_loop centerline driver", "sample_loop", centerline_controls, True),
        ("his_editor_track centerline driver", "his_editor_track", centerline_controls, True),
    ]
    rows = []
    for name, track_name, controls, closed_loop in cases:
        track = tracks[track_name]
        run = _run_race(track, controls, closed_loop)
        rows.append({"name": name, "track": track.to_dict(), "time_limit": time_limit_for(track), **run})
    _write(out, rows)


DRIVERS = ROOT / "web" / "data" / "drivers"
GA_MODELS = {
    "stage3_hairpin": ("any_track_hairpins_h16.npz", "Stage 3 car (loops and hairpins)"),
    "stage3_loops": ("any_track_h8.npz", "Stage 3 car (loops only)"),
}
PPO_SENSORS = ("ppo_sensors.zip", "PPO sensor car")


def _ga_spec(file: str, label: str) -> dict:
    network, genome = load_genome(ROOT / "models" / file)
    return {"kind": "tanh", "label": label, "sizes": list(network.sizes), "genome": genome.tolist(), "actionRepeat": 1}


def _ppo_spec(file: str, label: str) -> dict:
    from stable_baselines3 import PPO

    state = PPO.load(str(ROOT / "models" / file), device="cpu").policy.state_dict()

    def layer(prefix: str) -> dict:
        return {
            "weight": state[f"{prefix}.weight"].double().numpy().tolist(),
            "bias": state[f"{prefix}.bias"].double().numpy().tolist(),
        }

    hidden = [layer("mlp_extractor.policy_net.0"), layer("mlp_extractor.policy_net.2")]
    return {"kind": "mlp", "label": label, "hidden": hidden, "action": layer("action_net"), "actionRepeat": 4}


def numpy_policy_action(spec: dict, obs: np.ndarray) -> np.ndarray:
    """The PPO policy's deterministic action in float64: tanh, tanh, linear, clipped to [-1, 1]."""
    x = np.asarray(obs, dtype=float)
    for layer in spec["hidden"]:
        x = np.tanh(np.array(layer["weight"]) @ x + np.array(layer["bias"]))
    action = np.array(spec["action"]["weight"]) @ x + np.array(spec["action"]["bias"])
    return np.clip(action, -1.0, 1.0)


def export_drivers(out_dir: Path) -> dict[str, dict]:
    specs = {name: _ga_spec(file, label) for name, (file, label) in GA_MODELS.items()}
    specs["ppo_sensors"] = _ppo_spec(*PPO_SENSORS)
    for name, spec in specs.items():
        _write(out_dir / f"{name}.json", spec)
    return specs


def drive_exported(track: Track, spec: dict) -> dict:
    """Run an exported driver the way the browser Runner does: a new action every actionRepeat physics steps."""
    race = Race(track, stall_seconds=3.0, time_limit=time_limit_for(track))
    sensors = Sensors()
    walls = track.wall_segments()
    if spec["kind"] == "tanh":
        network = Network(tuple(spec["sizes"]))
        genome = np.array(spec["genome"])

        def act(obs):
            return network.forward(genome[None, :], obs[None, :])[0]
    else:

        def act(obs):
            return numpy_policy_action(spec, obs)

    action = np.zeros(2)
    states, actions = [], []
    while not race.done:
        if race.steps % spec["actionRepeat"] == 0:
            action = act(observe(race.car, walls, sensors))
        race.step(float(action[0]), float(action[1]))
        if len(states) < 600:
            car = race.car
            states.append([float(car.position[0]), float(car.position[1]), car.heading, car.speed, race.status.value])
            actions.append([float(action[0]), float(action[1])])
    return {
        "states": states,
        "actions": actions,
        "steps": race.steps,
        "final_status": race.status.value,
        "final_gates": race.gates_passed,
    }


def export_driver_fixtures(out: Path, specs: dict[str, dict]) -> None:
    tracks = fixture_tracks()
    rows = []
    for driver in ("stage3_hairpin", "ppo_sensors"):
        for track_name in ("grand_prix", "hand_drawn", "loop_100049", "hairpin_300019"):
            track = tracks[track_name]
            run = drive_exported(track, specs[driver])
            rows.append({"name": f"{driver} on {track_name}", "driver": driver, "track": track.to_dict(), **run})
    _write(out, rows)


TRACK_BANK = ROOT / "web" / "data" / "tracks.json"
SAMPLES = (
    ("grand_prix", "Grand Prix"),
    ("sample_loop", "Sample loop"),
    ("hand_drawn", "Hand-drawn"),
    ("hand_drawn_reverse", "Hand-drawn, reversed"),
    ("his_editor_track", "Editor track"),
)
# Unused by training (seeds below 100000) and by every held-out set (100000-400009).
BANK_EXTRA_SEEDS = tuple(range(500_000, 500_130))


def export_track_bank(out: Path) -> None:
    """Sample tracks plus the playground's random-track bank: the held-out test tracks and 130 fresh ones."""
    samples = [{"name": n, "label": label, "track": _rounded(Track.load(ROOT / "tracks" / f"{n}.json")).to_dict()} for n, label in SAMPLES]
    bank = [{"seed": s, "kind": "loop", "track": _rounded(t).to_dict()} for s, t in zip(TEST_SEEDS, held_out_tracks(TEST_SEEDS))]
    pins = held_out_tracks(HAIRPIN_TEST_SEEDS, "hairpin")
    bank += [{"seed": s, "kind": "hairpin", "track": _rounded(t).to_dict()} for s, t in zip(HAIRPIN_TEST_SEEDS, pins)]
    count = len(BANK_EXTRA_SEEDS)
    for i, seed in enumerate(BANK_EXTRA_SEEDS):
        kind = "loop" if i % 2 == 0 else "hairpin"
        track = track_from_seed(seed, 0.3 + 0.7 * i / (count - 1), kind)
        bank.append({"seed": seed, "kind": kind, "track": _rounded(track).to_dict()})
    _write(out, {"samples": samples, "bank": bank})


def main() -> None:
    parser = argparse.ArgumentParser(description="Export web assets and fixtures")
    parser.add_argument("what", choices=["drivers", "bank", "fixtures", "all"])
    args = parser.parse_args()
    if args.what in ("bank", "all"):
        export_track_bank(TRACK_BANK)
        print(f"wrote {TRACK_BANK}")
    if args.what in ("drivers", "all", "fixtures"):
        specs = export_drivers(DRIVERS)
        print(f"wrote drivers to {DRIVERS}")
    if args.what in ("fixtures", "all"):
        export_track_fixtures(FIXTURES / "tracks.json")
        export_physics_fixtures(FIXTURES / "physics.json")
        export_driver_fixtures(FIXTURES / "drivers.json", specs)
        print(f"wrote fixtures to {FIXTURES}")


if __name__ == "__main__":
    main()
