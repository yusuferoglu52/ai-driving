# tests/test_callbacks.py
from stable_baselines3.common.callbacks import CallbackList

from ai_driving.callbacks import build_callbacks
from ai_driving.env import build_vec_env


def test_build_callbacks_returns_callback_list_with_two_callbacks(tmp_path):
    eval_env = build_vec_env(n_envs=1, seed_offset=10_000)
    callbacks = build_callbacks(
        eval_env=eval_env,
        algo="ppo",
        eval_freq=1000,
        eval_episodes=1,
        models_dir=str(tmp_path),
    )
    assert isinstance(callbacks, CallbackList)
    assert len(callbacks.callbacks) == 2
    eval_env.close()
