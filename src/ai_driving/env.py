# src/ai_driving/env.py
"""Factory functions for the wrapped CarRacing-v3 environment used by PPO and SAC."""

from __future__ import annotations

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecFrameStack

FRAME_STACK = 4


def make_env(seed: int, render_mode: str | None = None) -> gym.Env:
    """Build a single wrapped, seeded CarRacing-v3 environment."""
    env = gym.make("CarRacing-v3", continuous=True, render_mode=render_mode)
    env = gym.wrappers.GrayscaleObservation(env, keep_dim=True)
    env = gym.wrappers.ClipAction(env)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def build_vec_env(n_envs: int, seed_offset: int = 0, render_mode: str | None = None) -> VecEnv:
    """Build an n_envs-wide vectorized env with frame-stacking applied.

    Each sub-environment gets a distinct seed (seed_offset + index) so parallel
    workers sample different procedural tracks.
    """
    env_fns = [
        (lambda seed=seed_offset + i: make_env(seed=seed, render_mode=render_mode))
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns)
    return VecFrameStack(vec_env, n_stack=FRAME_STACK)
