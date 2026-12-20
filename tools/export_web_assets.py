"""Export what the browser playground needs, and the fixtures that pin its port of sim/.

    python -m tools.export_web_assets fixtures    test fixtures in tests/web/fixtures/
"""

import argparse
import json
import math
from pathlib import Path

from evaluation.benchmark import time_limit_for
from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export web assets and fixtures")
    parser.add_argument("what", choices=["fixtures"])
    args = parser.parse_args()
    if args.what == "fixtures":
        export_track_fixtures(FIXTURES / "tracks.json")
        export_physics_fixtures(FIXTURES / "physics.json")
        print(f"wrote fixtures to {FIXTURES}")


if __name__ == "__main__":
    main()
