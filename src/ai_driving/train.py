# src/ai_driving/train.py
"""Train a PPO or SAC agent on CarRacing-v3.

Usage:
    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml
    uv run python -m ai_driving.train --algo sac --config configs/sac.yaml

Resume an interrupted run from a checkpoint:
    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml \\
        --resume-from models/ppo/checkpoints/ppo_130000_steps.zip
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
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Path to a checkpoint .zip (e.g. from models/{algo}/checkpoints/) to resume "
        "training from, instead of starting a fresh model. total_timesteps from --config "
        "(or --total-timesteps) is still the final target, not an additional budget.",
    )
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

    learn_timesteps = total_timesteps
    if args.resume_from:
        algo_cls = ALGOS[args.algo]
        model = algo_cls.load(args.resume_from, env=train_env, tensorboard_log=args.runs_dir)
        print(f"Resumed {args.algo} from {args.resume_from} at timestep {model.num_timesteps}")
        if args.algo == "sac":
            print(
                "NOTE: CheckpointCallback does not save the replay buffer, so SAC resumes "
                "with an empty buffer — it will briefly train on less diverse data until "
                "the buffer refills with new transitions. This is expected, not an error."
            )
        # SB3 treats `total_timesteps` as an *additional* budget on top of the loaded
        # model's num_timesteps when reset_num_timesteps=False (it adds them internally),
        # so pass the remaining budget here, not the absolute target, or the run would
        # overshoot total_timesteps by however many steps were already completed.
        learn_timesteps = total_timesteps - model.num_timesteps
        if learn_timesteps <= 0:
            print(
                f"Already at or past the {total_timesteps}-timestep target "
                f"(currently at {model.num_timesteps}); nothing to do."
            )
            train_env.close()
            eval_env.close()
            return
    else:
        model = build_model(
            args.algo, train_env, config, tensorboard_log=args.runs_dir, seed=args.seed
        )
    vec_eval_freq = max(config["eval_freq"] // n_envs, 1)
    callbacks = build_callbacks(
        eval_env=eval_env,
        algo=args.algo,
        eval_freq=vec_eval_freq,
        eval_episodes=config["eval_episodes"],
        models_dir=args.models_dir,
        # Checkpoint 5x less often than eval: at long total_timesteps budgets,
        # checkpointing on every eval tick accumulates checkpoints (each one a full
        # model+optimizer snapshot, ~GB-scale for SAC) fast enough to exhaust disk.
        checkpoint_freq=vec_eval_freq * 5,
    )

    model.learn(
        total_timesteps=learn_timesteps,
        callback=callbacks,
        reset_num_timesteps=args.resume_from is None,
    )
    model.save(f"{args.models_dir}/{args.algo}/final_model")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
