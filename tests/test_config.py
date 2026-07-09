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
