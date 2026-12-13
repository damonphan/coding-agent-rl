"""End-to-end checks of the training, snapshot export and plotting entry points."""

import json

import pytest

from coding_agent_rl.cli import main
from coding_agent_rl.config import TrainConfig
from coding_agent_rl.trainer import RunExistsError, Trainer
from coding_agent_rl.webapp.server import export_snapshot


def test_trainer_smoke(tmp_path):
    out = tmp_path / "run"
    final = Trainer(TrainConfig(steps=2, output_dir=str(out))).train()
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2]
    assert all(r["skipped"] for r in rows)  # the dummy policy is not trainable
    assert (out / "samples.jsonl").exists() and (out / "config.json").exists()
    assert final == out / "final"


def test_refuses_to_overwrite_a_run(tmp_path):
    cfg = TrainConfig(steps=1, output_dir=str(tmp_path / "run"))
    Trainer(cfg).train()
    with pytest.raises(RunExistsError):
        Trainer(cfg)
    Trainer(cfg, overwrite=True).train()


def test_cli_train_plain(tmp_path, capsys):
    out = tmp_path / "run"
    main(
        [
            "train",
            "--config",
            "configs/debug.json",
            "--ui",
            "plain",
            "--set",
            f"output_dir={out}",
            "--set",
            "steps=2",
        ]
    )
    stdout = capsys.readouterr().out
    assert "step 2/2" in stdout and "done" in stdout


def test_cli_rejects_bad_config(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(
            [
                "train",
                "--config",
                "configs/debug.json",
                "--set",
                "algo.group_size=1",
                "--set",
                f"output_dir={tmp_path}",
            ]
        )
    assert e.value.code == 2
    assert "group_size" in capsys.readouterr().err


def test_snapshot_export(tmp_path):
    runs = tmp_path / "runs"
    Trainer(TrainConfig(steps=2, output_dir=str(runs / "a"))).train()
    Trainer(TrainConfig(steps=1, output_dir=str(runs / "b"), seed=1)).train()
    html = export_snapshot(tmp_path, tmp_path / "site.html").read_text()
    blob = html.split('<script id="snapshot" type="application/json">')[1].split("</script>")[0]
    data = json.loads(blob)
    assert sorted(r["name"] for r in data["runs"]) == ["a", "b"]
    assert set(data["details"]) == {"a", "b"}
    assert len(data["details"]["a"]["train"]) == 2


def test_plot_exports(tmp_path):
    pytest.importorskip("matplotlib")
    from coding_agent_rl.plotting import plot_runs

    Trainer(TrainConfig(steps=2, output_dir=str(tmp_path / "a"))).train()
    files = plot_runs([tmp_path / "a"], tmp_path / "fig", formats=("png",))
    assert {f.name for f in files} >= {"heldout_solve_rate.png", "train_reward.png"}


@pytest.mark.slow
def test_hf_smoke(tmp_path):
    """Three real GRPO steps with Qwen2.5-Coder-0.5B (downloads weights on first run)."""
    pytest.importorskip("torch")
    main(
        [
            "train",
            "--config",
            "configs/smoke_hf.json",
            "--ui",
            "plain",
            "--set",
            f"output_dir={tmp_path / 'run'}",
            "--set",
            "steps=2",
        ]
    )
    assert (tmp_path / "run" / "final" / "adapter_model.safetensors").exists()
