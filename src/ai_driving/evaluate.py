# src/ai_driving/evaluate.py
"""Evaluate trained PPO and SAC checkpoints on a fixed set of eval seeds.

Usage:
    uv run python -m ai_driving.evaluate --models-dir models --out results
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import VecVideoRecorder

from ai_driving.env import build_vec_env

ALGOS = {"ppo": PPO, "sac": SAC}
EVAL_SEEDS = list(range(20_000, 20_030))  # 30 held-out seeds, more stable mean than 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--out", default="results")
    parser.add_argument("--video-dir", default="videos")
    return parser.parse_args()


def resolve_model_path(algo: str, models_dir: str) -> Path:
    """Prefer the EvalCallback's best checkpoint; fall back to the final one."""
    best = Path(models_dir) / algo / "best_model.zip"
    if best.exists():
        return best
    final = Path(models_dir) / algo / "final_model.zip"
    if final.exists():
        return final
    raise FileNotFoundError(
        f"No checkpoint found for {algo} under {models_dir} "
        f"(looked for best_model.zip and final_model.zip). Train {algo} first with train.py."
    )


def load_model_for_inference(algo: str, models_dir: str):
    """Load a checkpoint for pure inference (predict-only, never .learn() again).

    Off-policy algorithms (SAC) normally reallocate their full replay buffer on
    load, even though inference never touches it — at this project's buffer_size
    (100_000, image observations) that's ~7.4GB for no reason, and doing that
    while training runs are also live can exhaust system RAM. Overriding
    buffer_size to a trivial value at load time avoids that allocation; it has
    no effect on PPO (which has no replay buffer / no buffer_size).
    """
    return ALGOS[algo].load(
        resolve_model_path(algo, models_dir), custom_objects={"buffer_size": 1}
    )


def evaluate_algo(algo: str, models_dir: str) -> list[dict]:
    model = load_model_for_inference(algo, models_dir)

    rows = []
    for seed in EVAL_SEEDS:
        env = build_vec_env(n_envs=1, seed_offset=seed)
        obs = env.reset()
        done = [False]
        total_reward = 0.0
        steps = 0
        while not done[0]:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward[0]
            steps += 1
        rows.append({"algo": algo, "seed": seed, "reward": total_reward, "steps": steps})
        env.close()
    return rows


def record_rollout(algo: str, models_dir: str, video_dir: str, seed: int) -> None:
    model = load_model_for_inference(algo, models_dir)

    video_env = build_vec_env(n_envs=1, seed_offset=seed, render_mode="rgb_array")
    video_env = VecVideoRecorder(
        video_env,
        video_folder=video_dir,
        record_video_trigger=lambda step: step == 0,
        video_length=1000,
        name_prefix=f"{algo}-best",
    )
    obs = video_env.reset()
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = video_env.step(action)
        if done[0]:
            break
    video_env.close()


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["algo", "seed", "reward", "steps"])
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(rows: list[dict], out_path: Path) -> None:
    by_algo: dict[str, list[float]] = {}
    for row in rows:
        by_algo.setdefault(row["algo"], []).append(row["reward"])

    fig, ax = plt.subplots()
    ax.bar(list(by_algo.keys()), [sum(v) / len(v) for v in by_algo.values()])
    ax.set_ylabel("Mean eval reward")
    ax.set_title("PPO vs SAC on CarRacing-v3")
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)

    available_algos = []
    for algo in ALGOS:
        try:
            resolve_model_path(algo, args.models_dir)
        except FileNotFoundError:
            print(f"Skipping {algo}: no checkpoint under {args.models_dir}/{algo}")
            continue
        available_algos.append(algo)

    if not available_algos:
        raise FileNotFoundError(
            f"No trained checkpoints found under {args.models_dir}. Run train.py first."
        )

    all_rows: list[dict] = []
    for algo in available_algos:
        algo_rows = evaluate_algo(algo, args.models_dir)
        all_rows.extend(algo_rows)
        best_row = max(algo_rows, key=lambda row: row["reward"])
        record_rollout(algo, args.models_dir, args.video_dir, seed=best_row["seed"])

    write_csv(all_rows, out_dir / "eval_results.csv")
    plot_comparison(all_rows, out_dir / "comparison.png")


if __name__ == "__main__":
    main()
