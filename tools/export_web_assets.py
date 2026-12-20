"""Export what the browser playground needs, and the fixtures that pin its port of sim/.

    python -m tools.export_web_assets fixtures    test fixtures in tests/web/fixtures/
"""

import argparse
import json
from pathlib import Path

from sim.generator import HAIRPIN_TEST_SEEDS, TEST_SEEDS, held_out_tracks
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export web assets and fixtures")
    parser.add_argument("what", choices=["fixtures"])
    args = parser.parse_args()
    if args.what == "fixtures":
        export_track_fixtures(FIXTURES / "tracks.json")
        print(f"wrote {FIXTURES / 'tracks.json'}")


if __name__ == "__main__":
    main()
