# CarRacing PPO vs SAC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `uv`-managed Python project that trains PPO and SAC agents (Stable-Baselines3) on Gymnasium's `CarRacing-v2`, evaluates both on a fixed set of unseen procedural tracks, and produces a comparison report (CSV + plot + rollout videos).

**Architecture:** A shared `env.py` factory builds an identical wrapped/frame-stacked vectorized environment for both algorithms so the comparison is fair. `train.py` is a thin CLI over SB3's `PPO`/`SAC` + `EvalCallback`/`CheckpointCallback`. `evaluate.py` loads both trained checkpoints, runs them on the same held-out seeds, and writes metrics/plots/videos.

**Tech Stack:** Python (uv), Gymnasium (`box2d` extra), Stable-Baselines3, PyTorch (CUDA), PyYAML, pandas, matplotlib, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-09-carracing-ppo-vs-sac-design.md`.
- Shell is **PowerShell** (Windows) — every command in this plan is PowerShell/`uv`, not bash.
- Use `python`, never `python3`.
- Dependency management via `uv` (`uv sync`, `uv run ...`).
- No git repository exists yet (user declined `git init` for now) — **skip every "Commit" step**; instead check off the task and move on. Re-add commits later if the user initializes git.
- Local GPU is an RTX 3060 (laptop) — training must use CUDA when available but must not crash if it's ever unavailable (fall back to CPU with a warning).
- PPO and SAC must share the exact same env wrapper chain and the exact same `total_timesteps` / `eval_freq` / `eval_episodes` budget — this is required for the comparison to be fair (per spec).
- Per CLAUDE.md testing policy: only critical logic gets unit tests (`env.py`, `config.py`, `callbacks.py`). `train.py` and `evaluate.py` are integration scripts validated by a smoke run, not unit tests.

---

### Task 1: Project Scaffolding & Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `src/ai_driving/__init__.py`
- Create: `.gitignore`
- Create directories: `configs/`, `models/`, `videos/`, `runs/`, `results/`, `tests/`

**Interfaces:**
- Consumes: nothing.
- Produces: a working `uv` environment (`uv run ...` resolves the `ai_driving` package), directory skeleton every later task writes into.

- [ ] **Step 1: Create the directory skeleton**

```powershell
New-Item -ItemType Directory -Force -Path src/ai_driving, configs, models, videos, runs, results, tests | Out-Null
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "ai-driving"
version = "0.1.0"
description = "RL agent that learns to drive in CarRacing-v2 (PPO vs SAC)"
requires-python = ">=3.10,<3.12"
dependencies = [
    "gymnasium[box2d]>=1.0,<2.0",
    "stable-baselines3[extra]>=2.3,<3.0",
    "pyyaml>=6.0",
    "matplotlib>=3.8",
    "pandas>=2.2",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/ai_driving"]
```

- [ ] **Step 3: Write `src/ai_driving/__init__.py`**

```python
"""ai_driving: RL agents that learn to drive in Gymnasium's CarRacing-v2."""
```

- [ ] **Step 4: Install dependencies**

Run: `uv sync`

Expected: ends with `Installed N packages` and no errors.

Windows troubleshooting: if it fails while building `box2d-py`/`Box2D` with an error mentioning `swig.exe` not found, SWIG is missing (needed to compile Box2D's Python bindings on Windows). Fix with:

```powershell
uv add --dev swig
uv sync
```

- [ ] **Step 5: Verify CUDA is visible to PyTorch**

Run:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Expected: `True` then `NVIDIA GeForce RTX 3060 Laptop GPU` (exact name may vary slightly).

If it prints `False`: the default PyPI `torch` wheel installed is CPU-only. Check your driver's CUDA version with `nvidia-smi`, then reinstall a matching CUDA build, e.g.:

```powershell
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
```

(replace `cu121` with the index matching your installed CUDA version — this step is machine-specific and intentionally not automated in `pyproject.toml`).

- [ ] **Step 6: Write `.gitignore`** (for when git is initialized later)

```
.venv/
__pycache__/
*.pyc
models/
videos/
runs/
results/
.pytest_cache/
```

- [ ] **Step 7: Mark task complete** (no commit — no git repo yet)

---

### Task 2: Environment Wrapper (`env.py`)

**Files:**
- Create: `src/ai_driving/env.py`
- Test: `tests/test_env.py`

**Interfaces:**
- Consumes: `gymnasium`, `stable_baselines3.common.monitor.Monitor`, `stable_baselines3.common.vec_env.{SubprocVecEnv, VecFrameStack, VecEnv}`.
- Produces:
  - `FRAME_STACK: int` (module-level constant, value `4`).
  - `make_env(seed: int, render_mode: str | None = None) -> gym.Env` — one wrapped, seeded `CarRacing-v2` instance.
  - `build_vec_env(n_envs: int, seed_offset: int = 0, render_mode: str | None = None) -> VecEnv` — an `n_envs`-wide `SubprocVecEnv` with frame-stacking applied, observation shape `(96, 96, FRAME_STACK)`.

**Design note:** frame-stacking is applied at the *vectorized-env* level via `VecFrameStack` (stacks along the channel axis → shape `(96, 96, 4)`), not inside `make_env` via `gymnasium.wrappers.FrameStackObservation` (which would add a leading axis, shape `(4, 96, 96, 1)`, incompatible with Stable-Baselines3's image-space auto-detection). This mirrors SB3's standard Atari/CarRacing pattern.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_env.py -v`
Expected: `ModuleNotFoundError: No module named 'ai_driving.env'` (or collection error) — `env.py` doesn't exist yet.

- [ ] **Step 3: Write the implementation**

```python
# src/ai_driving/env.py
"""Factory functions for the wrapped CarRacing-v2 environment used by PPO and SAC."""

from __future__ import annotations

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecFrameStack

FRAME_STACK = 4


def make_env(seed: int, render_mode: str | None = None) -> gym.Env:
    """Build a single wrapped, seeded CarRacing-v2 environment."""
    env = gym.make("CarRacing-v2", continuous=True, render_mode=render_mode)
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_env.py -v`
Expected: `5 passed`.

- [ ] **Step 5: Mark task complete** (no commit — no git repo yet)

---

### Task 3: Config Loader (`config.py`) + YAML Configs

**Files:**
- Create: `src/ai_driving/config.py`
- Create: `configs/ppo.yaml`
- Create: `configs/sac.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `pyyaml`.
- Produces:
  - `REQUIRED_KEYS: set[str]`.
  - `load_config(path: str | Path) -> dict` — raises `ValueError` if required keys are missing.
  - `configs/ppo.yaml`, `configs/sac.yaml` — both readable by `load_config`, both with identical `total_timesteps`, `eval_freq`, `eval_episodes` (fair-comparison constraint).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
import pytest

from ai_driving.config import REQUIRED_KEYS, load_config


def test_load_ppo_config_has_required_keys():
    config = load_config("configs/ppo.yaml")
    assert REQUIRED_KEYS.issubset(config.keys())
    assert config["algo"] == "ppo"


def test_load_sac_config_has_required_keys():
    config = load_config("configs/sac.yaml")
    assert REQUIRED_KEYS.issubset(config.keys())
    assert config["algo"] == "sac"


def test_ppo_and_sac_share_the_same_training_budget():
    ppo_config = load_config("configs/ppo.yaml")
    sac_config = load_config("configs/sac.yaml")
    assert ppo_config["total_timesteps"] == sac_config["total_timesteps"]
    assert ppo_config["eval_freq"] == sac_config["eval_freq"]
    assert ppo_config["eval_episodes"] == sac_config["eval_episodes"]


def test_load_config_missing_keys_raises(tmp_path):
    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("algo: ppo\n")

    with pytest.raises(ValueError, match="missing required keys"):
        load_config(incomplete)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: `ModuleNotFoundError: No module named 'ai_driving.config'` (and the two YAML files don't exist yet either).

- [ ] **Step 3: Write `config.py`**

```python
# src/ai_driving/config.py
"""Load and validate training configuration YAML files."""

from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED_KEYS = {
    "algo",
    "total_timesteps",
    "n_envs",
    "learning_rate",
    "eval_freq",
    "eval_episodes",
    "policy_kwargs",
}


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = REQUIRED_KEYS - config.keys()
    if missing:
        raise ValueError(f"Config {path} is missing required keys: {sorted(missing)}")

    return config
```

- [ ] **Step 4: Write `configs/ppo.yaml`**

```yaml
algo: ppo
total_timesteps: 1000000
n_envs: 8
learning_rate: 0.0003
n_steps: 512
batch_size: 256
n_epochs: 10
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
ent_coef: 0.0
eval_freq: 10000
eval_episodes: 5
policy_kwargs:
  normalize_images: true
```

- [ ] **Step 5: Write `configs/sac.yaml`**

```yaml
algo: sac
total_timesteps: 1000000
n_envs: 8
learning_rate: 0.0003
buffer_size: 100000
learning_starts: 10000
batch_size: 256
tau: 0.005
gamma: 0.99
train_freq: 1
gradient_steps: 1
eval_freq: 10000
eval_episodes: 5
policy_kwargs:
  normalize_images: true
```

- [ ] **Step 6: Run the test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: `4 passed`.

- [ ] **Step 7: Mark task complete** (no commit — no git repo yet)

---

### Task 4: Callback Factory (`callbacks.py`)

**Files:**
- Create: `src/ai_driving/callbacks.py`
- Test: `tests/test_callbacks.py`

**Interfaces:**
- Consumes: `ai_driving.env.build_vec_env` (Task 2), `stable_baselines3.common.callbacks.{CallbackList, CheckpointCallback, EvalCallback}`.
- Produces: `build_callbacks(eval_env: VecEnv, algo: str, eval_freq: int, eval_episodes: int, models_dir: str) -> CallbackList`. Saves best model to `{models_dir}/{algo}/best_model.zip` and periodic checkpoints to `{models_dir}/{algo}/checkpoints/`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_callbacks.py -v`
Expected: `ModuleNotFoundError: No module named 'ai_driving.callbacks'`.

- [ ] **Step 3: Write `callbacks.py`**

```python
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
        save_freq=eval_freq,
        save_path=f"{models_dir}/{algo}/checkpoints",
        name_prefix=algo,
    )
    return CallbackList([eval_callback, checkpoint_callback])
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_callbacks.py -v`
Expected: `1 passed`.

- [ ] **Step 5: Mark task complete** (no commit — no git repo yet)

---

### Task 5: Training Script (`train.py`)

**Files:**
- Create: `src/ai_driving/train.py`

**Interfaces:**
- Consumes: `ai_driving.env.build_vec_env` (Task 2), `ai_driving.config.load_config` (Task 3), `ai_driving.callbacks.build_callbacks` (Task 4).
- Produces: CLI `python -m ai_driving.train --algo {ppo,sac} --config <path> [--total-timesteps N]`. Writes `models/{algo}/final_model.zip`, `models/{algo}/best_model.zip` (once `EvalCallback` has run at least once), and TensorBoard logs under `runs/`.

No unit tests for this task (integration script) — verified via a smoke run per the spec's test plan.

- [ ] **Step 1: Write `train.py`**

```python
# src/ai_driving/train.py
"""Train a PPO or SAC agent on CarRacing-v2.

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
    return parser.parse_args()


def build_model(algo: str, env, config: dict, tensorboard_log: str):
    algo_cls = ALGOS[algo]
    model_kwargs = {k: v for k, v in config.items() if k not in NON_MODEL_KEYS}
    return algo_cls(
        "CnnPolicy",
        env,
        verbose=1,
        tensorboard_log=tensorboard_log,
        device="cuda" if torch.cuda.is_available() else "cpu",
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

    model = build_model(args.algo, train_env, config, tensorboard_log=args.runs_dir)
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
```

- [ ] **Step 2: Smoke-test PPO with a tiny timestep budget**

Run: `uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml --total-timesteps 2000`

Expected: SB3's training log table prints, the process exits 0, and:

```powershell
Test-Path models/ppo/final_model.zip
```

prints `True`.

- [ ] **Step 3: Smoke-test SAC with a tiny timestep budget**

Run: `uv run python -m ai_driving.train --algo sac --config configs/sac.yaml --total-timesteps 2000`

Expected: exits 0, `Test-Path models/sac/final_model.zip` prints `True`. Note: with `learning_starts: 10000` in `configs/sac.yaml`, a 2000-step smoke run won't perform any gradient updates — that's fine, this step only verifies the pipeline doesn't crash, not that learning occurred.

- [ ] **Step 4: Mark task complete** (no commit — no git repo yet)

---

### Task 6: Evaluation Script (`evaluate.py`)

**Files:**
- Create: `src/ai_driving/evaluate.py`

**Interfaces:**
- Consumes: `ai_driving.env.build_vec_env` (Task 2), checkpoints written by Task 5 (`models/{algo}/best_model.zip` or `models/{algo}/final_model.zip`).
- Produces: CLI `python -m ai_driving.evaluate --models-dir models --out results --video-dir videos`. Writes `results/eval_results.csv`, `results/comparison.png`, `videos/{algo}-best-*.mp4`.

No unit tests for this task (integration script) — verified via a smoke run.

- [ ] **Step 1: Write `evaluate.py`**

```python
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
EVAL_SEEDS = [20_000, 20_001, 20_002, 20_003, 20_004]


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


def evaluate_algo(algo: str, models_dir: str) -> list[dict]:
    model = ALGOS[algo].load(resolve_model_path(algo, models_dir))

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


def record_best_rollout(algo: str, models_dir: str, video_dir: str) -> None:
    model = ALGOS[algo].load(resolve_model_path(algo, models_dir))

    video_env = build_vec_env(n_envs=1, seed_offset=EVAL_SEEDS[0], render_mode="rgb_array")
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
    ax.set_title("PPO vs SAC on CarRacing-v2")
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
        all_rows.extend(evaluate_algo(algo, args.models_dir))
        record_best_rollout(algo, args.models_dir, args.video_dir)

    write_csv(all_rows, out_dir / "eval_results.csv")
    plot_comparison(all_rows, out_dir / "comparison.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-test evaluation against the Task 5 checkpoints**

Run: `uv run python -m ai_driving.evaluate --models-dir models --out results --video-dir videos`

Expected: exits 0, no "Skipping" lines (both `ppo` and `sac` checkpoints exist from Task 5's smoke runs), and:

```powershell
Test-Path results/eval_results.csv
Test-Path results/comparison.png
```

both print `True`, and `videos/` contains at least two `.mp4` files (one per algo).

- [ ] **Step 3: Mark task complete** (no commit — no git repo yet)

---

### Task 7: README & Final Full-Scale Instructions

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing (documentation only).
- Produces: `README.md` documenting setup, smoke-testing, and the real full-scale training run.

- [ ] **Step 1: Write `README.md`**

```markdown
# ai_driving — PPO vs SAC on CarRacing-v2

Reinforcement learning experiment: train PPO and SAC (Stable-Baselines3) to drive
in Gymnasium's `CarRacing-v2`, then compare them on a fixed set of held-out
procedural tracks.

## Setup

    uv sync

If `box2d-py`/`Box2D` fails to build on Windows with a `swig.exe not found`
error:

    uv add --dev swig
    uv sync

Verify the RTX 3060 is visible to PyTorch:

    uv run python -c "import torch; print(torch.cuda.is_available())"

If this prints `False`, reinstall a CUDA-enabled torch build matching your
driver (check with `nvidia-smi`):

    uv pip install torch --index-url https://download.pytorch.org/whl/cu121

## Run the tests

    uv run pytest -v

## Smoke test (verify the pipeline doesn't crash, ~1-2 minutes)

    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml --total-timesteps 2000
    uv run python -m ai_driving.train --algo sac --config configs/sac.yaml --total-timesteps 2000
    uv run python -m ai_driving.evaluate --models-dir models --out results --video-dir videos

## Full training run

Each config trains for 1,000,000 timesteps with 8 parallel envs — expect several
hours on an RTX 3060 laptop. Run PPO and SAC one after another (or in separate
terminals if you have the VRAM/CPU headroom):

    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml
    uv run python -m ai_driving.train --algo sac --config configs/sac.yaml

Watch progress live in TensorBoard:

    uv run tensorboard --logdir runs

## Compare results

    uv run python -m ai_driving.evaluate --models-dir models --out results --video-dir videos

Outputs:
- `results/eval_results.csv` — per-seed reward/steps for both algorithms.
- `results/comparison.png` — bar chart of mean eval reward, PPO vs SAC.
- `videos/{algo}-best-*.mp4` — rollout of each algorithm's best checkpoint.

## Project layout

- `src/ai_driving/env.py` — shared wrapped/frame-stacked env factory (both algos use this).
- `src/ai_driving/config.py` — YAML config loader + validation.
- `src/ai_driving/callbacks.py` — eval + checkpoint callback factory.
- `src/ai_driving/train.py` — training CLI.
- `src/ai_driving/evaluate.py` — evaluation/comparison CLI.
- `configs/{ppo,sac}.yaml` — hyperparameters (same `total_timesteps`/`eval_freq`/`eval_episodes` for a fair comparison).
```

- [ ] **Step 2: Mark task complete** (no commit — no git repo yet)

---

## Self-Review Notes

- **Spec coverage:** environment (Task 2), algorithms/fair comparison (Tasks 3–5), project structure (Task 1), data flow train+eval (Tasks 5–6), error handling — GPU fallback (Task 5), missing-checkpoint errors (Task 6), missing-config-key errors (Task 3), test plan — `env.py`/`config.py`/`callbacks.py` unit-tested, `train.py`/`evaluate.py` smoke-tested (Tasks 5–6). Out-of-scope items (multi-agent, 3D engines, sim-to-real, W&B) are intentionally absent.
- **Frame-stack correctness:** confirmed `VecFrameStack` at the vec-env level (not `gymnasium.wrappers.FrameStackObservation` inside `make_env`) is required for SB3's `CnnPolicy` image-space auto-detection to work — this is called out explicitly in Task 2's design note so the implementer doesn't "simplify" it back to the wrong approach.
- **Fair comparison constraint:** enforced both as data (`configs/ppo.yaml`/`configs/sac.yaml` share identical budget fields) and as a test (`test_ppo_and_sac_share_the_same_training_budget` in Task 3).
