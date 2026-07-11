# src/ai_driving/watch.py
"""Watch a trained PPO or SAC agent drive live in a window.

Usage:
    uv run python -m ai_driving.watch --algo ppo
    uv run python -m ai_driving.watch --algo sac --episodes 5
"""

from __future__ import annotations

import argparse

from ai_driving.env import build_vec_env
from ai_driving.evaluate import ALGOS, load_model_for_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=sorted(ALGOS.keys()), required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model_for_inference(args.algo, args.models_dir)
    env = build_vec_env(n_envs=1, seed_offset=args.seed, render_mode="human")

    for episode in range(args.episodes):
        obs = env.reset()
        done = [False]
        total_reward = 0.0
        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward[0]
        print(f"Episode {episode + 1}/{args.episodes}: reward={total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    main()
