"""Command-line interface: ``car train | eval | audit | dashboard | plot | ui``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import webbrowser
from pathlib import Path
from typing import Any

from .config import ConfigError, TrainConfig, load_config

log = logging.getLogger("coding_agent_rl")


def _parse_overrides(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _quiet_third_party() -> None:
    """Silence transformers' load-time warnings and progress bars under the live UI."""
    try:
        from transformers.utils import logging as hf_logging
    except ImportError:
        return
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()


# ---------------------------------------------------------------- commands
def cmd_train(args: argparse.Namespace) -> None:
    from .tracking import RichUI, make_ui
    from .trainer import Trainer

    cfg = load_config(args.config, _parse_overrides(args.set))
    ui = make_ui(args.ui)
    live = isinstance(ui, RichUI)
    _setup_logging(args, rich=live)
    if live:
        _quiet_third_party()
    log.info("loading %s", cfg.policy.model_name or cfg.policy.kind)
    Trainer(cfg, ui=ui, overwrite=args.overwrite).train()


def _load_eval_setup(args: argparse.Namespace):
    """Config, problems, policy, sandbox and reward for evaluating a run's checkpoint."""
    from .data import load_problems
    from .policies import build_policy
    from .rewards import build_reward
    from .sandbox import SubprocessSandbox
    from .utils import seed_everything

    _setup_logging(args, rich=sys.stdout.isatty())
    run = Path(args.run)
    cfg = TrainConfig.from_json(run / "config.json")
    cfg.policy.gradient_checkpointing = False
    if args.checkpoint != "none":
        adapter = run / args.checkpoint
        if not adapter.exists():
            raise ConfigError(f"checkpoint not found: {adapter}")
        cfg.policy.adapter_path = str(adapter)
    if args.dataset:
        cfg.eval_dataset_path = args.dataset
    if not cfg.eval_dataset_path:
        raise ConfigError("no eval dataset: the run has none configured; pass --dataset")
    cfg.validate()

    problems = load_problems(cfg.eval_dataset_path)
    if args.limit:
        problems = problems[: args.limit]
    seed_everything(cfg.seed)
    if sys.stdout.isatty():
        _quiet_third_party()
    log.info("loading %s (%s)", cfg.policy.model_name, args.checkpoint)
    policy = build_policy(cfg.policy)
    sandbox = SubprocessSandbox(cfg.sandbox.timeout_s, cfg.sandbox.memory_mb)
    reward_fn = build_reward(cfg.reward)
    return run, cfg, problems, policy, sandbox, reward_fn


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import EvalResult, evaluate, paired_comparison

    run, cfg, problems, policy, sandbox, reward_fn = _load_eval_setup(args)

    def run_eval() -> EvalResult:
        return evaluate(
            policy,
            problems,
            sandbox,
            reward_fn,
            mode=cfg.env.mode,
            max_turns=cfg.env.max_turns,
            temperature=cfg.policy.eval_temperature,
            max_workers=cfg.sandbox.max_workers,
        )

    log.info("evaluating %s on %d problems", args.checkpoint, len(problems))
    trained = run_eval()
    baseline = comparison = None
    if args.baseline and args.checkpoint != "none":
        log.info("evaluating the base model on the same problems")
        with policy.adapter_disabled():
            baseline = run_eval()
        comparison = paired_comparison(baseline, trained)

    name = args.checkpoint + (f"-n{args.limit}" if args.limit else "")
    out = run / "eval" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "dataset": cfg.eval_dataset_path,
                "n": len(problems),
                "temperature": cfg.policy.eval_temperature,
                "max_turns": cfg.env.max_turns,
                "trained": trained.to_dict(),
                "baseline": baseline.to_dict() if baseline else None,
                "comparison": comparison,
            },
            indent=1,
        )
    )
    _print_eval(args.checkpoint, trained.metrics(), comparison, cfg.env.max_turns, len(problems))
    print(f"wrote {out}")


def _print_eval(name, metrics, comparison, max_turns, n) -> None:
    rows = [
        ("first try", "eval/pass@1_first_try", "first_try"),
        (f"within {max_turns} turns", "eval/solved_within_turns", "solved"),
    ]
    print(f"\n{name} on {n} problems")
    for label, mkey, ckey in rows:
        line = f"  {label:<18} {metrics[mkey]:6.1%}"
        if comparison:
            c = comparison[ckey]
            line += (
                f"   base {c['base']:6.1%}   gained {c['gained']:>3}   lost {c['lost']:>3}"
                f"   McNemar p = {c['p_value']:.2g}"
            )
        print(line)


def cmd_audit(args: argparse.Namespace) -> None:
    from .audit import audit_trajectories, compare, report, to_dict
    from .evaluation import eval_episodes

    if args.checkpoint == "none":
        raise ConfigError("audit compares a trained checkpoint with the base model; pick one")
    run, cfg, problems, policy, sandbox, reward_fn = _load_eval_setup(args)

    def episodes():
        return eval_episodes(
            policy,
            problems,
            sandbox,
            reward_fn,
            mode=cfg.env.mode,
            max_turns=cfg.env.max_turns,
            temperature=cfg.policy.eval_temperature,
            max_workers=cfg.sandbox.max_workers,
        )

    log.info("auditing %s on %d problems", args.checkpoint, len(problems))
    trained = audit_trajectories(episodes())
    log.info("auditing the base model on the same problems")
    with policy.adapter_disabled():
        base = audit_trajectories(episodes())
    result = compare(base, trained)

    name = args.checkpoint + (f"-n{args.limit}" if args.limit else "")
    out = run / "audit" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "dataset": cfg.eval_dataset_path,
                "n_problems": len(problems),
                **result,
                "solutions": {"trained": to_dict(trained), "base": to_dict(base)},
            },
            indent=1,
        )
    )
    print(f"\nreward-hacking audit: {run.name}/{args.checkpoint} vs base model")
    print(report(result))
    print(f"wrote {out}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    from .webapp.server import export_snapshot

    out = export_snapshot(".", args.output)
    print(f"wrote {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())


def cmd_plot(args: argparse.Namespace) -> None:
    try:
        from .plotting import plot_runs
    except ImportError as e:  # pragma: no cover
        raise ConfigError("plotting needs matplotlib: pip install -e '.[viz]'") from e
    for path in plot_runs(args.runs, args.output, tuple(args.formats), args.smoothing):
        print(f"wrote {path}")


def cmd_ui(args: argparse.Namespace) -> None:
    from .webapp import serve

    serve(".", port=args.port, open_browser=not args.no_open)


# ---------------------------------------------------------------- entry points
def _setup_logging(args: argparse.Namespace, rich: bool) -> None:
    from .utils import setup_logging

    setup_logging(logging.DEBUG if getattr(args, "verbose", False) else logging.INFO, rich=rich)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="car", description="RL training for coding agents.")
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a policy with GRPO")
    t.add_argument("--config", default="configs/debug.json", help="JSON config file")
    t.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set algo.lr=1e-5 (repeatable)",
    )
    t.add_argument(
        "--ui",
        choices=["auto", "rich", "plain", "none"],
        default="auto",
        help="console output (auto: live dashboard on a terminal, plain otherwise)",
    )
    t.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    t.add_argument("-v", "--verbose", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate a checkpoint on the held-out set")
    e.add_argument("--run", required=True, help="run directory, e.g. runs/mac_qwen05b")
    e.add_argument(
        "--checkpoint", default="final", help="checkpoint dir name, or 'none' for the base model"
    )
    e.add_argument(
        "--baseline", action="store_true", help="also evaluate the base model and compare"
    )
    e.add_argument("--limit", type=int, default=0, help="only the first N problems (0 = all)")
    e.add_argument("--dataset", default="", help="override the run's eval dataset")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(func=cmd_eval)

    a = sub.add_parser(
        "audit", help="check a checkpoint for reward hacking (visible vs hidden tests)"
    )
    a.add_argument("--run", required=True, help="run directory, e.g. runs/mac_qwen05b")
    a.add_argument("--checkpoint", default="final", help="checkpoint dir name")
    a.add_argument("--limit", type=int, default=0, help="only the first N problems (0 = all)")
    a.add_argument("--dataset", default="", help="override the run's eval dataset")
    a.add_argument("-v", "--verbose", action="store_true")
    a.set_defaults(func=cmd_audit)

    d = sub.add_parser("dashboard", help="export the site as one read-only HTML file (for sharing)")
    d.add_argument("-o", "--output", default=None, help="output file (default: runs/site.html)")
    d.add_argument("--open", action="store_true", help="open it in the browser")
    d.set_defaults(func=cmd_dashboard)

    p = sub.add_parser("plot", help="export publication figures (needs matplotlib)")
    p.add_argument("runs", nargs="+", help="run directories")
    p.add_argument("-o", "--output", default="figures", help="output directory")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--smoothing", type=float, default=0.9, help="EMA weight for reward curves")
    p.set_defaults(func=cmd_plot)

    u = sub.add_parser("ui", help="local web app: start and watch training runs")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-open", action="store_true", help="don't open the browser")
    u.set_defaults(func=cmd_ui)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ConfigError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)


def train_main() -> None:
    """``car-train`` alias kept for compatibility: same as ``car train``."""
    main(["train", *sys.argv[1:]])


if __name__ == "__main__":
    main()
