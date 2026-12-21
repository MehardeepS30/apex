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


def test_published_drivers_match_the_models(exported):
    """web/data/drivers is what visitors race: it must be the current export of models/."""
    for name, spec in exported.items():
        published = json.loads((ROOT / "web" / "data" / "drivers" / f"{name}.json").read_text())
        assert published == spec, f"{name}: run python -m tools.export_web_assets drivers"


def test_every_browser_driver_has_parity_runs(exported):
    runs = json.loads((ROOT / "tests" / "web" / "fixtures" / "drivers.json").read_text())
    assert {r["driver"] for r in runs} == set(exported)


def test_track_bank_seeds_are_unused(tmp_path):
    from sim.generator import HAIRPIN_TEST_SEEDS, HELD_OUT, TEST_SEEDS, TRAIN_SEED_LIMIT
    from tools.export_web_assets import BANK_EXTRA_SEEDS, export_track_bank

    out = tmp_path / "tracks.json"
    export_track_bank(out)
    data = json.loads(out.read_text())
    published = json.loads((ROOT / "web" / "data" / "tracks.json").read_text())
    for new, old in zip(data["samples"] + data["bank"], published["samples"] + published["bank"], strict=True):
        assert {k: v for k, v in new.items() if k != "track"} == {k: v for k, v in old.items() if k != "track"}
        # 0.01 px of slack: another platform's libm may round the last digit differently
        np.testing.assert_allclose(new["track"]["control_points"], old["track"]["control_points"], atol=0.011)
        np.testing.assert_allclose(new["track"]["width"], old["track"]["width"])
    seeds = [row["seed"] for row in data["bank"]]
    extra = [s for s in seeds if s not in TEST_SEEDS and s not in HAIRPIN_TEST_SEEDS]
    assert extra == list(BANK_EXTRA_SEEDS) and len(extra) == 130
    assert all(s >= 500_000 and s >= TRAIN_SEED_LIMIT and s not in HELD_OUT for s in extra)
    assert [s for s in seeds if s in TEST_SEEDS] == list(TEST_SEEDS)
    assert [s for s in seeds if s in HAIRPIN_TEST_SEEDS] == list(HAIRPIN_TEST_SEEDS)
    assert [s["name"] for s in data["samples"]] == ["grand_prix", "sample_loop", "hand_drawn", "hand_drawn_reverse", "editor_track"]
    for row in data["bank"]:
        assert not Track.from_dict(row["track"]).self_intersects(), row["seed"]
    # Samples are the project's own drivable tracks. The reversed hand-drawn track (34 px road) sits on the
    # edge of the strict fold check at its tightest U, in Python too, so samples are only required to load.
    for row in data["samples"]:
        assert Track.from_dict(row["track"]).is_valid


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
