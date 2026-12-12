import json

import pytest

from coding_agent_rl.config import ConfigError, TrainConfig, load_config


def test_shipped_configs_validate():
    from pathlib import Path

    for path in Path("configs").glob("*.json"):
        load_config(path)


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match=r"algo\.learning_rate"):
        TrainConfig.from_dict({"algo": {"learning_rate": 1e-5}})


def test_invalid_values_are_all_reported():
    cfg = TrainConfig.from_dict({"steps": 0, "env": {"mode": "fly"}, "algo": {"group_size": 1}})
    with pytest.raises(ConfigError) as e:
        cfg.validate()
    msg = str(e.value)
    assert "steps" in msg and "env.mode" in msg and "group_size" in msg


def test_eval_every_requires_dataset():
    with pytest.raises(ConfigError, match="eval_dataset_path"):
        TrainConfig(eval_every=10).validate()


def test_overrides(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"steps": 3}))
    cfg = load_config(path, {"algo.lr": 3e-5, "env.max_turns": 1})
    assert (cfg.steps, cfg.algo.lr, cfg.env.max_turns) == (3, 3e-5, 1)


def test_roundtrip():
    cfg = TrainConfig()
    assert TrainConfig.from_dict(cfg.to_dict()) == cfg
