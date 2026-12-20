import csv
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from drive import DriveApp
from evo.ga import GAConfig
from evo.network import Network, load_genome, save_genome
from play import network_controls, record_gif
from sim.sensors import Sensors
from sim.track import Track
from train import LOG_FIELDS, parse_hidden, train


def test_parse_hidden_layer_sizes():
    assert parse_hidden("16") == (16,)
    assert parse_hidden("16,8") == (16, 8)
    assert parse_hidden("") == ()


def test_training_writes_log_and_genomes(tmp_path):
    track = Track.load("tracks/sample_loop.json")
    network = Network((Sensors().count + 1, 6, 2))
    config = GAConfig(population=12, elite=2, time_limit=6.0)
    best, fitness = train([track], network, config, 3, tmp_path, seed=0, log=lambda _: None)
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert list(rows[0]) == LOG_FIELDS and len(rows) == 3
    assert max(float(r["best_fitness"]) for r in rows) == pytest.approx(fitness, abs=1e-4)
    loaded_net, loaded = load_genome(tmp_path / "best.npz")
    assert loaded_net == network
    np.testing.assert_array_equal(loaded, best)
    assert (tmp_path / "first.npz").exists()


def test_play_records_a_gif(tmp_path):
    pygame.init()
    network = Network((Sensors().count + 1, 2))
    genome = np.zeros(network.genome_size)
    genome[-2] = 0.4
    save_genome(tmp_path / "g.npz", network, genome)
    net, loaded = load_genome(tmp_path / "g.npz")
    app = DriveApp(Track.load("tracks/sample_loop.json"))
    frames = record_gif(app, network_controls(net, loaded), tmp_path / "run.gif", every=6, scale=0.25, max_seconds=3.0)
    assert frames > 5 and (tmp_path / "run.gif").stat().st_size > 1000
    pygame.quit()


def test_random_track_training_writes_log_and_best(tmp_path):
    from evo.random_training import LOG_FIELDS as RANDOM_FIELDS
    from evo.random_training import train_on_random_tracks

    network = Network((Sensors().count + 1, 4, 2))
    config = GAConfig(population=8, elite=2)
    train_on_random_tracks(network, config, 2, tmp_path, seed=0, tracks_per_generation=1, validate_every=2, log=lambda _: None)
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert list(rows[0]) == RANDOM_FIELDS and len(rows) == 2
    assert rows[1]["test_finish_rate"] != "nan" and rows[0]["test_finish_rate"] == "nan"
    for name in ("first.npz", "best.npz", "last.npz"):
        assert (tmp_path / name).exists()
