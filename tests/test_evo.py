import numpy as np
import pytest

from evo.ga import GAConfig, fitness_from_fleet, next_generation, run_generation
from evo.network import Network, load_genome, save_genome
from sim.fleet import FINISHED, STALLED, Fleet
from sim.sensors import Sensors
from sim.track import Track


def loop() -> Track:
    return Track.load("tracks/sample_loop.json")


def test_genome_size_counts_weights_and_biases():
    assert Network((10, 16, 2)).genome_size == 10 * 16 + 16 + 16 * 2 + 2
    assert Network((10, 2)).genome_size == 22


def test_forward_gives_one_bounded_action_pair_per_genome():
    net = Network((10, 8, 2))
    rng = np.random.default_rng(0)
    genomes = net.random_genomes(6, rng, scale=3.0)
    actions = net.forward(genomes, rng.uniform(0, 1, (6, 10)))
    assert actions.shape == (6, 2) and np.all(np.abs(actions) <= 1.0)


def test_forward_matches_a_hand_computed_network():
    net = Network((2, 2, 1))
    w1, b1, w2, b2 = np.array([[1.0, -1.0], [0.5, 2.0]]), np.array([0.1, -0.2]), np.array([[1.5], [-0.5]]), np.array([0.3])
    genome = np.concatenate([w1.ravel(), b1, w2.ravel(), b2])
    obs = np.array([0.4, -0.7])
    expected = np.tanh(np.tanh(obs @ w1 + b1) @ w2 + b2)
    np.testing.assert_allclose(net.forward(genome[None, :], obs[None, :])[0], expected)


def test_each_genome_sees_only_its_own_observation():
    net = Network((3, 4, 2))
    rng = np.random.default_rng(1)
    genomes, obs = net.random_genomes(4, rng), rng.uniform(0, 1, (4, 3))
    together = net.forward(genomes, obs)
    for i in range(4):
        np.testing.assert_allclose(together[i], net.forward(genomes[i : i + 1], obs[i : i + 1])[0])


def test_save_and_load_genome(tmp_path):
    net = Network((10, 12, 2))
    genome = net.random_genomes(1, np.random.default_rng(2))[0]
    save_genome(tmp_path / "best.npz", net, genome)
    loaded_net, loaded = load_genome(tmp_path / "best.npz")
    assert loaded_net == net
    np.testing.assert_array_equal(loaded, genome)


def test_bad_layer_sizes_are_rejected():
    with pytest.raises(ValueError):
        Network((10,))


def test_same_seed_gives_identical_fitness():
    net, config, sensors = Network((10, 8, 2)), GAConfig(population=20, time_limit=8.0), Sensors()
    genomes = net.random_genomes(20, np.random.default_rng(4))
    first = run_generation(net, genomes, [loop()], sensors, config)
    second = run_generation(net, genomes.copy(), [loop()], sensors, config)
    np.testing.assert_array_equal(first, second)


def test_elites_survive_unchanged_and_population_size_holds():
    config = GAConfig(population=20, elite=3)
    rng = np.random.default_rng(5)
    genomes = rng.normal(size=(20, 30))
    fitness = rng.random(20)
    children = next_generation(genomes, fitness, config, rng)
    assert children.shape == genomes.shape
    np.testing.assert_array_equal(children[:3], genomes[np.argsort(fitness)[::-1][:3]])


def test_no_mutation_means_children_only_mix_parent_weights():
    config = GAConfig(population=10, elite=2, mutation_rate=0.0)
    rng = np.random.default_rng(6)
    genomes = rng.normal(size=(10, 12))
    children = next_generation(genomes, rng.random(10), config, rng)
    for child in children:
        assert all(np.any(np.isclose(genomes[:, j], child[j])) for j in range(12))


def test_a_slow_finish_beats_almost_finishing_and_a_fast_finish_beats_a_slow_one():
    config = GAConfig(time_limit=30.0)
    fleet = Fleet(loop(), 3, time_limit=30.0)
    fleet.status[:] = [FINISHED, FINISHED, STALLED]
    fleet.gates_passed[:] = [fleet.total_gates, fleet.total_gates, fleet.total_gates - 1]
    fleet.end_step[:] = [600, 1790, 1800]
    fast, slow, almost = fitness_from_fleet(fleet, config)
    assert fast > slow > almost


def test_evolution_improves_on_a_short_run():
    net, config, sensors = Network((10, 8, 2)), GAConfig(population=30, elite=4, time_limit=10.0), Sensors()
    rng = np.random.default_rng(7)
    genomes = net.random_genomes(config.population, rng, config.init_sd)
    track = loop()
    first = run_generation(net, genomes, [track], sensors, config)
    best = first.max()
    for _ in range(4):
        genomes = next_generation(genomes, run_generation(net, genomes, [track], sensors, config), config, rng)
    final = run_generation(net, genomes, [track], sensors, config)
    assert final.max() >= best
    assert final.mean() > first.mean()
