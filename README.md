# ai_driving — PPO vs SAC on CarRacing-v3

Reinforcement learning experiment: train PPO and SAC (Stable-Baselines3) to drive
in Gymnasium's `CarRacing-v3`, then compare them on a fixed set of held-out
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

**SAC memory note:** SAC's replay buffer is configured with `buffer_size: 100000` 
(see `configs/sac.yaml`). With image observations, this allocates approximately 
7.4GB of RAM. Close other memory-heavy applications before running, or lower 
`buffer_size` in `configs/sac.yaml` if you encounter a `MemoryError`.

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
