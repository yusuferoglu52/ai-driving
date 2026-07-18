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

Each config trains for 5,000,000 timesteps with 8 parallel envs — expect a day or
more on an RTX 3060 laptop, especially for SAC (see [Results](#results): SAC runs
at roughly a third of PPO's fps once gradient updates kick in). Run PPO and SAC
**one after another in the same terminal, not in parallel** — running both at once
exhausted this project's 16GB RAM mid-run and crashed both trainings (see
`--resume-from` below):

    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml
    uv run python -m ai_driving.train --algo sac --config configs/sac.yaml

**SAC memory note:** SAC's replay buffer is configured with `buffer_size: 100000` 
(see `configs/sac.yaml`). With image observations, this allocates approximately 
7.4GB of RAM. Close other memory-heavy applications before running, or lower 
`buffer_size` in `configs/sac.yaml` if you encounter a `MemoryError`.

**Resuming an interrupted run:** `train.py` can continue from any checkpoint under
`models/{algo}/checkpoints/` (or from `final_model.zip`) without losing progress:

    uv run python -m ai_driving.train --algo ppo --config configs/ppo.yaml \
        --resume-from models/ppo/checkpoints/ppo_130000_steps.zip

Checkpoints save every 5x the eval frequency (not every eval) to keep disk usage
manageable over a long run — SAC checkpoints are large (~700MB each, full
model+optimizer state).

Watch progress live in TensorBoard:

    uv run tensorboard --logdir runs

## Watch a trained agent drive

    uv run python -m ai_driving.watch --algo ppo
    uv run python -m ai_driving.watch --algo sac --episodes 5

Opens a live `render_mode="human"` window instead of writing a video file.

## Compare results

    uv run python -m ai_driving.evaluate --models-dir models --out results --video-dir videos

Outputs:

- `results/eval_results.csv` — per-seed reward/steps for both algorithms, evaluated
  on 30 held-out seeds (`EVAL_SEEDS` in `evaluate.py`) using each algorithm's best
  checkpoint (`models/{algo}/best_model.zip`, falling back to `final_model.zip` if
  no best checkpoint was saved yet).
- `results/comparison.png` — bar chart of mean eval reward, PPO vs SAC.
- `videos/{algo}-best-*.mp4` — rollout of each algorithm's single highest-reward
  episode among the 30 eval seeds.

To regenerate the charts in [Results](#results) below from the current
`results/eval_results.csv`:

    uv run python -m ai_driving.report

## Results

*(From a 5,000,000-timestep run per algorithm; see below for why "best checkpoint"
rather than "final checkpoint" is what's reported and used by `evaluate.py`/`watch.py`.)*

| Algorithm | Best checkpoint (mean, 30 seeds) | Final (5M) checkpoint (mean, 30 seeds) |
| --- | --- | --- |
| **PPO** | **736.7** (at ~2.05M steps) | 564.9 |
| **SAC** | 522.0 (at ~1.6M steps) | 213.7 |

![Best checkpoint vs. final checkpoint, PPO vs SAC](assets/best_vs_final.png)

**Key finding: both algorithms peaked well before 5M steps, then got worse with
continued training** — SAC much more severely (-308 mean reward from peak to final)
than PPO (-172). This is why `evaluate.py`'s `resolve_model_path()` always prefers
`best_model.zip` (the checkpoint `EvalCallback` found to score highest during
training) over `final_model.zip` (whatever the policy happened to be at the last
timestep) — for both algorithms here, training didn't stop, but recognizing the
best checkpoint mattered a lot more than training longer.

![Reward distribution per algorithm, 30 held-out seeds](assets/reward_distribution.png)

Both algorithms' best checkpoints show a **bimodal reward distribution**: most
episodes land near CarRacing's informal "solved" threshold (~900), but a minority
score very low (near 0, occasionally negative for SAC). Watching the rollout videos
(`videos/{algo}-best-*.mp4`) shows why: the agent drives well until it goes off-track,
at which point it rarely recovers — off-track states are rare during training, so
neither policy learned a strong recovery behavior for them. Longer training or
explicit recovery-oriented reward shaping would likely be needed to close that gap,
not just a bigger `total_timesteps`.

**Bottom line: PPO's best checkpoint (736.7) is the strongest result in this
experiment**, ahead of SAC's best (522.0) by a wider margin than a single small
sample suggested — the fair, apples-to-apples comparison (same wrapper chain, same
`total_timesteps`, same 30 held-out eval seeds) favors PPO on CarRacing-v3 at this
budget.

Raw numbers backing the first chart: `assets/best_vs_final.csv`. Full 30-seed
per-episode data backing the second chart: `results/eval_results.csv` (regenerate
with `uv run python -m ai_driving.evaluate`).

## Project layout

- `src/ai_driving/env.py` — shared wrapped/frame-stacked env factory (both algos use this).
- `src/ai_driving/config.py` — YAML config loader + validation.
- `src/ai_driving/callbacks.py` — eval + checkpoint callback factory.
- `src/ai_driving/train.py` — training CLI (supports `--resume-from`).
- `src/ai_driving/evaluate.py` — evaluation/comparison CLI.
- `src/ai_driving/watch.py` — live-render a trained agent in a window.
- `src/ai_driving/report.py` — regenerate the [Results](#results) charts from `results/eval_results.csv` and `assets/best_vs_final.csv`.
- `configs/{ppo,sac}.yaml` — hyperparameters (same `total_timesteps`/`eval_freq`/`eval_episodes` for a fair comparison).
- `assets/` — tracked charts/data referenced by this README (unlike `results/`, `models/`, `videos/`, which are gitignored, regenerated pipeline output).
