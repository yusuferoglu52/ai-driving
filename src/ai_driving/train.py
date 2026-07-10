# src/ai_driving/train.py
"""Train a PPO or SAC agent on CarRacing-v3.

Usage:
    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml
    uv run python -m ai_driving.train --algo sac --config configs/sac.yaml
"""

from __future__ import annotations

import argparse

import torch
from stable_baselines3 import PPO, SAC

from ai_driving.callbacks import build_callbacks
from ai_driving.config import load_config
from ai_driving.env import build_vec_env

ALGOS = {"ppo": PPO, "sac": SAC}
NON_MODEL_KEYS = {"algo", "total_timesteps", "n_envs", "eval_freq", "eval_episodes"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=sorted(ALGOS.keys()), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(algo: str, env, config: dict, tensorboard_log: str, seed: int = 0):
    algo_cls = ALGOS[algo]
    model_kwargs = {k: v for k, v in config.items() if k not in NON_MODEL_KEYS}
    return algo_cls(
        "CnnPolicy",
        env,
        verbose=1,
        tensorboard_log=tensorboard_log,
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=seed,
        **model_kwargs,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    total_timesteps = args.total_timesteps or config["total_timesteps"]

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, training will run on CPU.")

    n_envs = config["n_envs"]
    train_env = build_vec_env(n_envs=n_envs, seed_offset=0)
    eval_env = build_vec_env(n_envs=1, seed_offset=10_000)

    model = build_model(
        args.algo, train_env, config, tensorboard_log=args.runs_dir, seed=args.seed
    )
    callbacks = build_callbacks(
        eval_env=eval_env,
        algo=args.algo,
        eval_freq=max(config["eval_freq"] // n_envs, 1),
        eval_episodes=config["eval_episodes"],
        models_dir=args.models_dir,
    )

    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    model.save(f"{args.models_dir}/{args.algo}/final_model")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
