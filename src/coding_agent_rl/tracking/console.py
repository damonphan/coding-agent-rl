"""Training console: a live Rich dashboard for terminals, compact lines otherwise.

The console is only a view. Every number it shows is also written to
``metrics.jsonl`` by :class:`~coding_agent_rl.tracking.logger.RunLogger`.
"""

from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from ..config import TrainConfig

CONSOLE = Console(highlight=False)

ACCENT = "cyan"
MUTED = "grey62"
BORDER = "grey35"
_SPARK = "▁▂▃▄▅▆▇█"
_AVG_N = 20

EVAL_FIRST = "eval/pass@1_first_try"
EVAL_WITHIN = "eval/solved_within_turns"


# ---------------------------------------------------------------- formatting helpers
def sparkline(values: list[float | None], width: int = 24) -> str:
    """Unicode sparkline of the last ``width`` non-missing values."""
    vals = [v for v in values if v is not None][-width:]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return _SPARK[3] * len(vals)
    return "".join(_SPARK[round((v - lo) / (hi - lo) * (len(_SPARK) - 1))] for v in vals)


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    s = round(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt(value: float | None, kind: str) -> str:
    if value is None:
        return "–"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "s":
        return f"{value:.1f}s"
    if kind == "rate":
        return f"{value:.2f}/s"
    return f"{value:.3f}"


def _delta(cur: float | None, base: float | None) -> Text:
    if cur is None or base is None:
        return Text("–", style=MUTED)
    d = (cur - base) * 100
    style = "green" if d > 0 else "red" if d < 0 else MUTED
    return Text(f"{d:+.1f} pt", style=style)


# ---------------------------------------------------------------- run state
@dataclass
class RunInfo:
    """Static description of a run, shown in the console header."""

    run_dir: str
    model: str
    device: str
    steps: int
    batch_size: int
    group_size: int
    max_turns: int
    lr: float
    lora_r: int
    kl_coef: float
    reward: str
    mode: str
    seed: int
    eval_size: int
    eval_every: int

    @classmethod
    def from_config(cls, cfg: TrainConfig, device: str = "") -> RunInfo:
        p, a = cfg.policy, cfg.algo
        return cls(
            run_dir=cfg.output_dir,
            model=p.model_name or p.kind,
            device=device,
            steps=cfg.steps,
            batch_size=cfg.batch_size,
            group_size=a.group_size,
            max_turns=cfg.env.max_turns,
            lr=a.lr,
            lora_r=p.lora_r,
            kl_coef=a.kl_coef,
            reward=cfg.reward.kind,
            mode=cfg.env.mode,
            seed=cfg.seed,
            eval_size=cfg.eval_size if cfg.eval_dataset_path and cfg.eval_every else 0,
            eval_every=cfg.eval_every,
        )


class History:
    """Accumulates metric rows and derives what the views display."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.evals: list[dict[str, Any]] = []
        self.checkpoint: tuple[int, str] | None = None
        self.loop_start: float | None = None

    def add(self, row: dict[str, Any]) -> None:
        if "reward_mean" in row:
            self.rows.append(row)
        if EVAL_WITHIN in row:
            self.evals.append(row)

    @property
    def step(self) -> int:
        return self.rows[-1]["step"] if self.rows else 0

    def series(self, key: str) -> list[float | None]:
        return [r.get(key) for r in self.rows]

    def last(self, key: str) -> float | None:
        return self.rows[-1].get(key) if self.rows else None

    def avg(self, key: str, n: int = _AVG_N) -> float | None:
        vals = [v for v in self.series(key)[-n:] if v is not None]
        return statistics.fmean(vals) if vals else None

    def rate(
        self, num: str | float, den: str, n: int = _AVG_N, updates_only: bool = False
    ) -> tuple[float | None, float | None]:
        """(last, rolling mean) of num/den per row, where num is a key or a constant."""
        rows = [r for r in self.rows if not (updates_only and r.get("skipped"))]
        vals: list[float | None] = []
        for r in rows[-n:]:
            top = r.get(num) if isinstance(num, str) else num
            bottom = r.get(den)
            vals.append(top / bottom if top is not None and bottom else None)
        clean = [v for v in vals if v is not None]
        return (vals[-1] if vals else None, statistics.fmean(clean) if clean else None)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.rows if r.get("skipped"))

    @property
    def baseline(self) -> dict[str, Any] | None:
        return self.evals[0] if self.evals else None

    def elapsed(self) -> float | None:
        return time.monotonic() - self.loop_start if self.loop_start is not None else None

    def eta(self, total_steps: int) -> float | None:
        """Remaining time from the wall-clock pace so far (periodic evals included)."""
        elapsed, done = self.elapsed(), self.step
        if elapsed is None or done == 0:
            return None
        return elapsed / done * (total_steps - done)


# ---------------------------------------------------------------- UIs
class TrainingUI:
    """Interface the trainer reports to. The base class is a silent no-op."""

    def __init__(self) -> None:
        self.info: RunInfo | None = None
        self.history = History()
        self.phase_name = "starting"

    def start(self, info: RunInfo) -> None:
        self.info = info

    def loop_started(self) -> None:
        self.history.loop_start = time.monotonic()

    def phase(self, name: str) -> None:
        self.phase_name = name

    def log(self, row: dict[str, Any]) -> None:
        self.history.add(row)

    def checkpoint(self, step: int, path: str) -> None:
        self.history.checkpoint = (step, path)

    def stop(self) -> None:
        """Release the terminal (also called when training fails)."""

    def finish(self, final_path: str) -> None:
        self.phase_name = "done"
        self.stop()


class PlainUI(TrainingUI):
    """One compact line per step and per evaluation; suited to logs and CI."""

    def __init__(self, stream=None) -> None:
        super().__init__()
        self.stream = stream or sys.stdout

    def _print(self, msg: str) -> None:
        print(msg, file=self.stream, flush=True)

    def start(self, info: RunInfo) -> None:
        super().start(info)
        self._print(
            f"run {info.run_dir} | {info.model} on {info.device or '?'} | "
            f"{info.steps} steps, batch {info.batch_size} x group {info.group_size}, "
            f"lr {info.lr:g}, max turns {info.max_turns}, seed {info.seed}"
        )

    def log(self, row: dict[str, Any]) -> None:
        super().log(row)
        h, info = self.history, self.info
        assert info is not None
        if "reward_mean" in row:
            parts = [
                f"step {row['step']:>{len(str(info.steps))}}/{info.steps}",
                f"reward {row['reward_mean']:.3f} (avg{_AVG_N} {h.avg('reward_mean'):.3f})",
                f"solved 1st {row['first_try_solve_rate']:.3f} all {row['solve_rate']:.3f}",
                f"signal {row.get('frac_groups_with_signal', 0):.2f}",
            ]
            if row.get("skipped"):
                parts.append(f"update skipped ({row.get('skip_reason', 'n/a')})")
            else:
                parts.append(f"loss {row.get('loss', 0):.4f} gnorm {row.get('grad_norm', 0):.3f}")
            parts.append(f"{row.get('time_step_s', 0):.1f}s")
            parts.append(f"eta {fmt_duration(h.eta(info.steps))}")
            self._print(" | ".join(parts))
        if EVAL_WITHIN in row:
            base = h.baseline
            delta = ""
            if base is not None and base is not row:
                delta = f" | vs baseline {(row[EVAL_WITHIN] - base[EVAL_WITHIN]) * 100:+.1f} pt"
            self._print(
                f"eval step {row['step']} | first try {row[EVAL_FIRST] * 100:.1f}% | "
                f"within {info.max_turns} turns {row[EVAL_WITHIN] * 100:.1f}%{delta}"
            )

    def checkpoint(self, step: int, path: str) -> None:
        super().checkpoint(step, path)
        self._print(f"checkpoint step {step} -> {path}")

    def finish(self, final_path: str) -> None:
        super().finish(final_path)
        self._print(f"done | final adapter -> {final_path}")


class RichUI(TrainingUI):
    """In-place live dashboard. Log messages render above it."""

    def __init__(self, console: Console = CONSOLE) -> None:
        super().__init__()
        self.console = console
        self.live: Live | None = None

    def start(self, info: RunInfo) -> None:
        super().start(info)
        self.live = Live(
            get_renderable=self.render,
            console=self.console,
            refresh_per_second=2,
            transient=False,
            redirect_stdout=True,
            redirect_stderr=True,
        )
        self.live.start()

    def stop(self) -> None:
        if self.live is not None:
            self.live.refresh()
            self.live.stop()
            self.live = None

    def finish(self, final_path: str) -> None:
        super().finish(final_path)
        self.console.print(Text.assemble(("Final adapter  ", MUTED), (final_path, ACCENT)))

    # ------------------------------------------------------------ rendering
    def render(self) -> RenderableType:
        info = self.info
        if info is None:
            return Text("")
        wide = self.console.width >= 110
        body = Table.grid(expand=True, padding=(0, 3))
        if wide:
            body.add_column(ratio=11)
            body.add_column(ratio=10)
            body.add_row(
                self._training_table(),
                Group(self._eval_table(), Text(""), self._system_table()),
            )
        else:
            body.add_column()
            tables = (self._training_table(), self._eval_table(), self._system_table())
            for k, table in enumerate(tables):
                if k:
                    body.add_row(Text(""))
                body.add_row(table)
        return Panel(
            Group(self._header(), Text(""), self._progress(), Text(""), body),
            title=Text.assemble(("coding-agent-rl", "bold"), ("  " + info.run_dir, MUTED)),
            title_align="left",
            border_style=BORDER,
            box=box.ROUNDED,
            padding=(1, 2),
        )

    def _header(self) -> Text:
        i = self.info
        assert i is not None
        sep = ("  ·  ", MUTED)
        lora = f"LoRA r{i.lora_r}" if i.lora_r else "full fine-tune"
        line1 = Text.assemble((i.model, "bold"), sep, (i.device or "?", ""), sep, lora, sep, "GRPO")
        cfg = [
            f"batch {i.batch_size} × group {i.group_size}",
            f"lr {i.lr:g}",
            f"max turns {i.max_turns}",
            f"kl {i.kl_coef:g}",
            f"reward {i.reward}",
            f"seed {i.seed}",
        ]
        return Text.assemble(line1, "\n", Text("  ·  ".join(cfg), style=MUTED))

    def _progress(self) -> Table:
        i, h = self.info, self.history
        assert i is not None
        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column(ratio=1)
        for _ in range(4):
            grid.add_column(justify="right", no_wrap=True)
        phase_style = {"done": "green", "evaluating": "yellow"}.get(self.phase_name, ACCENT)
        grid.add_row(
            ProgressBar(total=i.steps, completed=h.step, complete_style=ACCENT, style=BORDER),
            Text(f"{h.step}/{i.steps}", style="bold"),
            Text.assemble(("elapsed ", MUTED), fmt_duration(h.elapsed())),
            Text.assemble(("eta ", MUTED), fmt_duration(h.eta(i.steps))),
            Text(f"● {self.phase_name}", style=phase_style),
        )
        return grid

    def _table(self, title: str, *cols: str) -> Table:
        t = Table(
            box=None,
            pad_edge=False,
            padding=(0, 1),
            header_style=MUTED,
            title=title,
            title_justify="left",
            title_style="bold",
            expand=False,
        )
        t.add_column("", style=MUTED, no_wrap=True)
        for c in cols:
            t.add_column(c, justify="right", no_wrap=True)
        return t

    def _training_table(self) -> Table:
        i, h = self.info, self.history
        assert i is not None
        t = self._table("Training", "last", f"avg {_AVG_N}", "trend")
        rows = [
            ("reward", "reward_mean", "num"),
            ("solved, first try", "first_try_solve_rate", "pct"),
            (f"solved, ≤{i.max_turns} turns", "solve_rate", "pct"),
            ("groups with signal", "frac_groups_with_signal", "pct"),
            ("loss", "loss", "num"),
            ("grad norm", "grad_norm", "num"),
            ("step time", "time_step_s", "s"),
        ]
        for label, key, kind in rows:
            t.add_row(
                label,
                _fmt(h.last(key), kind),
                _fmt(h.avg(key), kind),
                Text(sparkline(h.series(key)), style=ACCENT),
            )
        if h.skipped:
            t.add_row("skipped updates", Text(str(h.skipped), style="yellow"), "", "")
        return t

    def _eval_table(self) -> Table:
        i, h = self.info, self.history
        assert i is not None
        title = "Held-out evaluation"
        if i.eval_size:
            title += f"  ({i.eval_size} problems, greedy)"
        t = self._table(title, "first try", f"≤{i.max_turns} turns", "")
        if not h.evals:
            t.add_row("baseline", "–", "–", Text("pending" if i.eval_size else "disabled"))
            return t
        base, last = h.evals[0], h.evals[-1]
        best = max(h.evals, key=lambda r: r[EVAL_WITHIN])
        t.add_row("baseline", _fmt(base[EVAL_FIRST], "pct"), _fmt(base[EVAL_WITHIN], "pct"), "")
        if len(h.evals) > 1:
            t.add_row(
                f"latest (step {last['step']})",
                _fmt(last[EVAL_FIRST], "pct"),
                _fmt(last[EVAL_WITHIN], "pct"),
                _delta(last[EVAL_WITHIN], base[EVAL_WITHIN]),
            )
            t.add_row(
                f"best (step {best['step']})",
                _fmt(best[EVAL_FIRST], "pct"),
                _fmt(best[EVAL_WITHIN], "pct"),
                _delta(best[EVAL_WITHIN], base[EVAL_WITHIN]),
            )
            t.caption = Text.assemble(
                ("history  ", MUTED), (sparkline([r[EVAL_WITHIN] for r in h.evals]), ACCENT)
            )
            t.caption_justify = "left"
        return t

    def _system_table(self) -> Table:
        i, h = self.info, self.history
        assert i is not None
        t = self._table("Throughput and system", "last", f"avg {_AVG_N}")
        eps = h.rate(i.batch_size * i.group_size, "time_rollout_s")
        seqs = h.rate("train_sequences", "time_update_s", updates_only=True)
        t.add_row("rollout episodes", _fmt(eps[0], "rate"), _fmt(eps[1], "rate"))
        t.add_row("update sequences", _fmt(seqs[0], "rate"), _fmt(seqs[1], "rate"))
        t.add_row(
            "rollout time", _fmt(h.last("time_rollout_s"), "s"), _fmt(h.avg("time_rollout_s"), "s")
        )
        t.add_row(
            "update time", _fmt(h.last("time_update_s"), "s"), _fmt(h.avg("time_update_s"), "s")
        )
        mem = [
            ("peak RSS", "mem_peak_rss_gb"),
            ("MPS allocated", "mem_mps_alloc_gb"),
            ("CUDA allocated", "mem_cuda_alloc_gb"),
        ]
        for label, key in mem:
            v = h.last(key)
            if v is not None:
                t.add_row(label, f"{v:.1f} GB", "")
        ck = h.checkpoint
        t.add_row("checkpoint", Text(f"step {ck[0]}" if ck else "–", style=""), "")
        return t


class NullUI(TrainingUI):
    """No output; for tests and library use."""


def make_ui(mode: str = "auto") -> TrainingUI:
    """``auto`` picks the live dashboard on an interactive terminal, plain lines otherwise."""
    if mode == "auto":
        mode = "rich" if CONSOLE.is_terminal and not CONSOLE.is_dumb_terminal else "plain"
    if mode == "rich":
        return RichUI()
    if mode == "plain":
        return PlainUI()
    if mode == "none":
        return NullUI()
    raise ValueError(f"unknown ui mode: {mode!r} (expected auto, rich, plain or none)")
