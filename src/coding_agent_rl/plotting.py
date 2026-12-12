"""Publication-quality figures from run logs (requires the ``viz`` extra: matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .dashboard.build import discover_runs, load_run

COLORS = ["#1f5fbf", "#d1495b", "#2a9d8f", "#e09f3e", "#6c4ab6", "#5c6670"]
WIDTH_IN = 3.4  # single column of a two-column paper


def ema(values: list[float | None], alpha: float) -> list[float | None]:
    """Debiased exponential moving average that skips missing values."""
    out: list[float | None] = []
    m, k = 0.0, 0
    for v in values:
        if v is None:
            out.append(None)
            continue
        k += 1
        m = alpha * m + (1 - alpha) * v
        out.append(m / (1 - alpha**k) if alpha else v)
    return out


def _style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e8eb",
            "grid.linewidth": 0.6,
            "axes.edgecolor": "#5f6670",
            "lines.linewidth": 1.4,
            "axes.axisbelow": True,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,  # embed TrueType so text stays editable
        }
    )


def _percent_axis(ax, locator, formatter, step: float = 0.05) -> None:
    ax.yaxis.set_major_locator(locator(step))
    ax.yaxis.set_major_formatter(formatter(1.0, decimals=0))


def _xy(rows: list[dict[str, Any]], key: str) -> tuple[list[int], list[float | None]]:
    return [r["step"] for r in rows], [r.get(key) for r in rows]


def plot_runs(
    run_paths: list[str | Path],
    out_dir: str | Path,
    formats: tuple[str, ...] = ("pdf", "png"),
    smoothing: float = 0.9,
) -> list[Path]:
    """Write held-out, reward and baseline figures for the given runs. Returns the files."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    _style()
    paths = [p for rp in run_paths for p in discover_runs(rp)]
    runs = [load_run(p, Path(".")) for p in paths]
    if not runs:
        raise FileNotFoundError("no runs found")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    multi = len(runs) > 1

    def save(fig, name: str) -> None:
        for fmt in formats:
            path = out / f"{name}.{fmt}"
            fig.savefig(path)
            written.append(path)
        plt.close(fig)

    # Held-out solve rate over training.
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.3))
    for i, r in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        turns = r["config"].get("env", {}).get("max_turns", "N")
        label = f"{r['name']}: " if multi else ""
        x, y = _xy(r["evals"], "eval/solved_within_turns")
        ax.plot(x, y, color=c, marker="o", ms=3, label=f"{label}within {turns} turns")
        x, y = _xy(r["evals"], "eval/pass@1_first_try")
        ax.plot(x, y, color=c, marker="o", ms=2.5, ls="--", lw=1, label=f"{label}first try")
    ax.set_xlabel("training step")
    ax.set_ylabel("held-out solve rate")
    _percent_axis(ax, MultipleLocator, PercentFormatter)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "heldout_solve_rate")

    # Training reward, raw and smoothed.
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.3))
    for i, r in enumerate(runs):
        c = COLORS[i % len(COLORS)]
        x, y = _xy(r["train"], "reward_mean")
        ax.plot(x, [v if v is not None else float("nan") for v in y], color=c, lw=0.6, alpha=0.3)
        smooth = [v if v is not None else float("nan") for v in ema(y, smoothing)]
        ax.plot(x, smooth, color=c, label=r["name"] if multi else f"EMA ({smoothing})")
    ax.set_xlabel("training step")
    ax.set_ylabel("training reward")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "train_reward")

    # Base vs trained on the full held-out set.
    compared = [
        (i, r, next((e for e in r["full_evals"] if e.get("comparison")), None))
        for i, r in enumerate(runs)
    ]
    compared = [(i, r, e) for i, r, e in compared if e is not None]
    if compared:
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.3))
        keys, labels = ["first_try", "solved"], ["first try", "within max turns"]
        width = 0.8 / (2 * len(compared))
        for j, (i, r, e) in enumerate(compared):
            c = COLORS[i % len(COLORS)]
            cmp = e["comparison"]
            for k, (key, alpha, tag) in enumerate(
                [("base", 0.35, "base"), ("new", 1.0, e["checkpoint"])]
            ):
                offset = (2 * j + k) * width - 0.4 + width / 2
                vals = [cmp[m][key] for m in keys]
                name = f"{r['name']}: {tag}" if multi else tag
                bars = ax.bar(
                    [x + offset for x in range(len(keys))],
                    vals,
                    width,
                    color=c,
                    alpha=alpha,
                    label=name,
                )
                ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], fontsize=6, padding=1)
        ax.set_xticks(range(len(keys)), labels)
        ax.set_ylabel(f"solve rate (n={compared[0][2]['n']})")
        _percent_axis(ax, MultipleLocator, PercentFormatter, step=0.1)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, loc="upper left")
        ax.set_ylim(
            0, max(cmp["solved"]["new"] for _, _, e in compared for cmp in [e["comparison"]]) * 1.3
        )
        save(fig, "baseline_comparison")
    return written
