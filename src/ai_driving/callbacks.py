# src/ai_driving/callbacks.py
"""Callback factory: periodic evaluation + checkpointing during training."""

from __future__ import annotations

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv


def build_callbacks(
    eval_env: VecEnv,
    algo: str,
    eval_freq: int,
    eval_episodes: int,
    models_dir: str,
    checkpoint_freq: int | None = None,
) -> CallbackList:
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{models_dir}/{algo}",
        log_path=f"{models_dir}/{algo}/eval_logs",
        eval_freq=eval_freq,
        n_eval_episodes=eval_episodes,
        deterministic=True,
        render=False,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq or eval_freq,
        save_path=f"{models_dir}/{algo}/checkpoints",
        name_prefix=algo,
    )
    return CallbackList([eval_callback, checkpoint_callback])
