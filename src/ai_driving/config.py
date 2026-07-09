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
