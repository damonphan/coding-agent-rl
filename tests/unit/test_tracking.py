import io
import json
import math

from rich.console import Console

from coding_agent_rl.tracking import PlainUI, RichUI, RunInfo, RunLogger, read_jsonl
from coding_agent_rl.tracking.console import fmt_duration, sparkline

INFO = RunInfo(
    run_dir="runs/x",
    model="m",
    device="cpu",
    steps=10,
    batch_size=2,
    group_size=4,
    max_turns=2,
    lr=1e-5,
    lora_r=16,
    kl_coef=0.0,
    reward="test_pass_rate",
    mode="write",
    seed=0,
    eval_size=5,
    eval_every=5,
)

ROWS = [
    {"step": 0, "eval/pass@1_first_try": 0.2, "eval/solved_within_turns": 0.3},
    {
        "step": 1,
        "reward_mean": 0.5,
        "solve_rate": 0.5,
        "first_try_solve_rate": 0.25,
        "frac_groups_with_signal": 1.0,
        "skipped": False,
        "loss": 0.1,
        "grad_norm": 0.4,
        "train_sequences": 8,
        "time_rollout_s": 2.0,
        "time_update_s": 1.0,
        "time_step_s": 3.0,
    },
    {
        "step": 2,
        "reward_mean": 0.0,
        "solve_rate": 0.0,
        "first_try_solve_rate": 0.0,
        "frac_groups_with_signal": 0.0,
        "skipped": True,
        "skip_reason": "no_reward_variance",
        "train_sequences": 0,
        "time_rollout_s": 2.0,
        "time_update_s": 0.0,
        "time_step_s": 2.0,
        "eval/pass@1_first_try": 0.4,
        "eval/solved_within_turns": 0.5,
    },
]


def test_logger_writes_strict_json(tmp_path):
    with RunLogger(tmp_path) as log:
        log.log_metrics({"step": 1, "loss": math.nan, "x": [math.inf]})
    line = (tmp_path / "metrics.jsonl").read_text()
    assert json.loads(line) == {"step": 1, "loss": None, "x": [None]}
    assert read_jsonl(tmp_path / "metrics.jsonl")[0]["loss"] is None


def test_sparkline_and_duration():
    assert sparkline([]) == ""
    assert sparkline([0, 1]) == "▁█"
    assert sparkline([None, 2, 2]) == "▄▄"
    assert fmt_duration(3725) == "1:02:05" and fmt_duration(65) == "1:05"


def test_plain_ui_reports_skips_and_eval_delta():
    buf = io.StringIO()
    ui = PlainUI(stream=buf)
    ui.start(INFO)
    ui.loop_started()
    for r in ROWS:
        ui.log(r)
    ui.finish("runs/x/final")
    out = buf.getvalue()
    assert "update skipped (no_reward_variance)" in out
    assert "+20.0 pt" in out
    assert "nan" not in out.lower()


def test_rich_ui_renders():
    buf = io.StringIO()
    console = Console(file=buf, width=140, force_terminal=True)
    ui = RichUI(console=console)
    ui.info = INFO
    ui.loop_started()
    for r in ROWS:
        ui.log(r)
    ui.checkpoint(2, "runs/x/checkpoint-2")
    console.print(ui.render())
    text = buf.getvalue()
    for needle in ("Training", "Held-out evaluation", "baseline", "skipped updates", "step 2"):
        assert needle in text
