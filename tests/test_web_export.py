"""The assets exported for the browser playground: fixtures, driver weights and the track bank."""

import json
from pathlib import Path

import numpy as np
import pytest

from evo.network import load_genome
from sim.track import Track
from tools.export_web_assets import (
    FIXTURE_TRACK_NAMES,
    export_drivers,
    export_track_fixtures,
    numpy_policy_action,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("drivers")
    export_drivers(out)
    return {p.stem: json.loads(p.read_text()) for p in out.glob("*.json")}


def test_ppo_export_matches_sb3(exported):
    from stable_baselines3 import PPO

    model = PPO.load(str(ROOT / "models" / "ppo_sensors.zip"), device="cpu")
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1.0, 1.0, size=(1000, 10)).astype(np.float32)
    expected, _ = model.predict(obs, deterministic=True)
    actual = np.array([numpy_policy_action(exported["ppo_sensors"], o) for o in obs])
    assert np.max(np.abs(actual - expected)) < 1e-4


def test_ga_export_roundtrip(exported):
    for name, file in (("stage3_hairpin", "any_track_hairpins_h16.npz"), ("stage3_loops", "any_track_h8.npz")):
        network, genome = load_genome(ROOT / "models" / file)
        assert exported[name]["sizes"] == list(network.sizes)
        np.testing.assert_array_equal(np.array(exported[name]["genome"]), genome)
        assert exported[name]["actionRepeat"] == 1
    assert exported["ppo_sensors"]["actionRepeat"] == 4


def test_runner_semantics_documented():
    runs = json.loads((ROOT / "tests" / "web" / "fixtures" / "drivers.json").read_text())
    ppo_runs = [r for r in runs if r["driver"] == "ppo_sensors"]
    assert ppo_runs
    for run in ppo_runs:
        actions = run["actions"]
        for k in range(1, len(actions)):
            if k % 4:
                assert actions[k] == actions[k - 1], f"{run['name']}: action changed at step {k}"


def test_track_fixtures_cover_named_tracks(tmp_path):
    out = tmp_path / "tracks.json"
    export_track_fixtures(out)
    fixtures = json.loads(out.read_text())
    assert [f["name"] for f in fixtures] == list(FIXTURE_TRACK_NAMES)
    for f in fixtures:
        track = Track.from_dict(f["track"])
        np.testing.assert_array_equal(np.array(f["centerline"]), track.centerline)
        assert f["self_intersects"] == track.self_intersects()
