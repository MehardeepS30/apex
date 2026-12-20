import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("cv2")

from gymnasium.utils.env_checker import check_env

from rl.camera import Camera, CameraConfig
from rl.env import CRASH_PENALTY, DriveEnv, course_progress
from sim.race import Race
from sim.track import Track

STRAIGHT = Track(np.array([[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]]), width=60.0)


@pytest.mark.parametrize("mode", ["sensors", "pixels"])
def test_environment_passes_gymnasium_checks(mode):
    check_env(DriveEnv(mode=mode, pool_size=2), skip_render_check=True)


def test_camera_shows_the_road_running_up_the_middle():
    camera = Camera(STRAIGHT, CameraConfig(size=84, view=240.0))
    image = camera.image(np.array([300.0, 300.0]), 0.0)
    assert image.shape == (84, 84) and image.dtype == np.uint8
    assert image[10, 42] == 255 and image[70, 42] == 255
    assert image[42, 5] == 0 and image[42, 78] == 0


def test_camera_turns_with_the_car():
    camera = Camera(STRAIGHT, CameraConfig(size=84, view=240.0))
    sideways = camera.image(np.array([300.0, 300.0]), np.pi / 2)
    assert sideways[60, 10] == 255 and sideways[60, 74] == 255 and sideways[20, 42] == 0


def test_driving_forward_earns_reward_and_reversing_into_the_cap_is_punished():
    env = DriveEnv(track=STRAIGHT)
    env.reset(seed=0)
    rewards = [env.step(np.array([1.0, 0.0]))[1] for _ in range(10)]
    assert sum(rewards) > 0
    env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        _, reward, terminated, truncated, info = env.step(np.array([-1.0, 0.0]))
        total += reward
        done = terminated or truncated
    assert info["status"] == "crashed" and total < -CRASH_PENALTY + 0.5


def test_finishing_ends_the_episode_with_a_bonus():
    env = DriveEnv(track=STRAIGHT)
    env.reset(seed=0)
    done, reward, info = False, 0.0, {}
    while not done:
        _, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0]))
        done = terminated or truncated
    assert info["status"] == "finished" and reward > 5


def test_course_progress_matches_the_fleet_definition():
    from sim.fleet import Fleet

    race, fleet = Race(STRAIGHT), Fleet(STRAIGHT, 1, stall_seconds=None, time_limit=None)
    for _ in range(40):
        race.step(1.0, 0.0)
        fleet.step(np.array([1.0]), np.array([0.0]))
    assert course_progress(race) == pytest.approx(fleet.progress()[0])


def test_track_pool_fills_then_reuses():
    env = DriveEnv(pool_size=3, refresh=0.0)
    env.reset(seed=1)
    for _ in range(6):
        env.reset()
    assert len(env.pool) == 3 and any(env.race.track is t for t in env.pool)


def test_tiny_ppo_run_saves_and_drives(tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    from rl.agent import PPOAgent, benchmark_agent

    model = PPO("MlpPolicy", DriveEnv(pool_size=2), n_steps=64, batch_size=32, n_epochs=1, seed=0, device="cpu")
    model.learn(128)
    model.save(tmp_path / "tiny.zip")
    scores = benchmark_agent(PPOAgent(tmp_path / "tiny.zip", "sensors", device="cpu"), [STRAIGHT])
    assert scores.finished.shape == (1, 1)
