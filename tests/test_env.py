# tests/test_env.py
import numpy as np

from ai_driving.env import FRAME_STACK, build_vec_env, make_env


def test_single_env_observation_space_is_grayscale_96x96x1():
    env = make_env(seed=0)
    assert env.observation_space.shape == (96, 96, 1)
    env.close()


def test_single_env_action_space_is_continuous_3d():
    env = make_env(seed=0)
    assert env.action_space.shape == (3,)
    assert np.all(env.action_space.low <= env.action_space.high)
    env.close()


def test_single_env_reset_returns_observation_within_space():
    env = make_env(seed=0)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.close()


def test_single_env_seeding_is_reproducible():
    env_a = make_env(seed=42)
    env_b = make_env(seed=42)
    obs_a, _ = env_a.reset(seed=42)
    obs_b, _ = env_b.reset(seed=42)
    assert np.array_equal(obs_a, obs_b)
    env_a.close()
    env_b.close()


def test_build_vec_env_applies_frame_stack():
    vec_env = build_vec_env(n_envs=2)
    assert vec_env.observation_space.shape == (96, 96, FRAME_STACK)
    assert vec_env.num_envs == 2
    vec_env.close()
