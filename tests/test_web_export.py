"""The assets exported for the browser playground: fixtures, driver weights and the track bank."""

import json

import numpy as np

from sim.track import Track
from tools.export_web_assets import FIXTURE_TRACK_NAMES, export_track_fixtures


def test_track_fixtures_cover_named_tracks(tmp_path):
    out = tmp_path / "tracks.json"
    export_track_fixtures(out)
    fixtures = json.loads(out.read_text())
    assert [f["name"] for f in fixtures] == list(FIXTURE_TRACK_NAMES)
    for f in fixtures:
        track = Track.from_dict(f["track"])
        np.testing.assert_array_equal(np.array(f["centerline"]), track.centerline)
        assert f["self_intersects"] == track.self_intersects()
