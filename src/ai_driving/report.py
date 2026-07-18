# src/ai_driving/report.py
"""Generate the README's comparison charts.

Reads results/eval_results.csv (produced by evaluate.py) and assets/best_vs_final.csv
(the best-checkpoint-vs-final-checkpoint comparison, computed by directly evaluating
both models/{algo}/best_model.zip and models/{algo}/final_model.zip on the same
EVAL_SEEDS from ai_driving.evaluate). Writes charts to assets/ so they're tracked in
git and render in README.md.

Usage:
    uv run python -m ai_driving.report
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PPO_COLOR = "#2a78d6"
SAC_COLOR = "#008300"
INK = "#0b0b0b"
MUTED_INK = "#52514e"
AXIS = "#c3c2b7"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

COLORS = {"ppo": PPO_COLOR, "sac": SAC_COLOR}
LABELS = {"ppo": "PPO", "sac": "SAC"}
ALGOS = ["ppo", "sac"]


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED_INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_best_vs_final(csv_path: Path, out_path: Path) -> None:
    summary: dict[str, dict[str, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            summary.setdefault(row["algo"], {})[row["stage"]] = float(row["mean_reward"])

    fig, ax = plt.subplots(figsize=(6, 4.5), facecolor=SURFACE)
    bar_width = 0.32

    for i, algo in enumerate(ALGOS):
        best = summary[algo]["best"]
        final = summary[algo]["final"]
        ax.bar(i - bar_width / 2, best, bar_width, color=COLORS[algo], alpha=1.0)
        ax.bar(i + bar_width / 2, final, bar_width, color=COLORS[algo], alpha=0.45)
        ax.text(i - bar_width / 2, best + 15, f"{best:.0f}", ha="center", fontsize=9, color=INK)
        ax.text(i + bar_width / 2, final + 15, f"{final:.0f}", ha="center", fontsize=9, color=INK)

    ax.set_xticks(range(len(ALGOS)))
    ax.set_xticklabels([LABELS[a] for a in ALGOS], color=INK)
    ax.set_ylim(0, max(v for algo in summary.values() for v in algo.values()) * 1.2)
    ax.set_ylabel("Mean reward (30 held-out seeds)", color=MUTED_INK)
    ax.set_title("Best checkpoint vs. final (5M) checkpoint", color=INK)
    _style_axes(ax)

    legend_handles = [
        Patch(facecolor=MUTED_INK, alpha=1.0, label="Best checkpoint"),
        Patch(facecolor=MUTED_INK, alpha=0.45, label="Final (5M)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper right", labelcolor=MUTED_INK)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reward_distribution(csv_path: Path, out_path: Path) -> None:
    by_algo: dict[str, list[float]] = {"ppo": [], "sac": []}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_algo[row["algo"]].append(float(row["reward"]))

    fig, ax = plt.subplots(figsize=(6, 4.5), facecolor=SURFACE)
    ax.boxplot(
        [by_algo[a] for a in ALGOS],
        positions=range(len(ALGOS)),
        widths=0.4,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.5},
        boxprops={"facecolor": "none", "edgecolor": AXIS, "linewidth": 1.2},
        whiskerprops={"color": AXIS, "linewidth": 1.2},
        capprops={"color": AXIS, "linewidth": 1.2},
    )

    rng = random.Random(0)
    for i, algo in enumerate(ALGOS):
        ys = by_algo[algo]
        xs = [i + rng.uniform(-0.12, 0.12) for _ in ys]
        ax.scatter(xs, ys, color=COLORS[algo], s=22, alpha=0.75, zorder=3, linewidths=0)

    ax.set_xticks(range(len(ALGOS)))
    ax.set_xticklabels([LABELS[a] for a in ALGOS], color=INK)
    ax.set_ylabel("Episode reward (30 held-out seeds)", color=MUTED_INK)
    ax.set_title("Reward distribution — best checkpoint per algorithm", color=INK)
    _style_axes(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    assets_dir = Path("assets")
    results_dir = Path("results")

    plot_best_vs_final(assets_dir / "best_vs_final.csv", assets_dir / "best_vs_final.png")
    plot_reward_distribution(
        results_dir / "eval_results.csv", assets_dir / "reward_distribution.png"
    )
    print("Wrote assets/best_vs_final.png and assets/reward_distribution.png")


if __name__ == "__main__":
    main()
