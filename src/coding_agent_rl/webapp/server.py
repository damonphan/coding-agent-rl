"""Local web app for launching and monitoring runs: ``car ui``.

The server binds to localhost only. Training and evaluation run as ordinary
``car train`` / ``car eval`` subprocesses, so a run started here is identical to one
started from the terminal and keeps running if the browser is closed. Run state is read
from the same files the CLI writes (``runs/<name>/metrics.jsonl`` and friends).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..config import ConfigError, load_config
from ..runs import discover_runs, load_episodes, load_metrics, load_run, read_config
from ..tracking.logger import json_safe

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MODELS = [
    # Code models
    {"id": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "note": "Tested on a 24 GB Mac (about 9 GB peak)."},
    {
        "id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "note": "About 3x slower per step than 0.5B on a Mac.",
    },
    {"id": "Qwen/Qwen2.5-Coder-3B-Instruct", "note": "Untested here; tight on a 24 GB Mac."},
    {"id": "Qwen/Qwen2.5-Coder-7B-Instruct", "note": "Untested here; needs a large CUDA GPU."},
    {
        "id": "deepseek-ai/deepseek-coder-1.3b-instruct",
        "note": "Older code model; a second family to compare.",
    },
    # General models
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "note": "Same size as Coder-0.5B without code training."},
    {"id": "Qwen/Qwen3-0.6B", "note": "Newer Qwen; thinking mode is turned off."},
    {"id": "Qwen/Qwen3-1.7B", "note": "Newer Qwen; thinking mode is turned off."},
    {"id": "Qwen/Qwen3-4B", "note": "Untested here; tight on a 24 GB Mac."},
    {
        "id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "note": "Small open model, weak at code to start.",
    },
    {"id": "microsoft/Phi-4-mini-instruct", "note": "3.8B; untested here, tight on a 24 GB Mac."},
    {
        "id": "meta-llama/Llama-3.2-1B-Instruct",
        "note": "Gated: accept its license on Hugging Face and run `hf auth login` first.",
    },
    {
        "id": "google/gemma-3-1b-it",
        "note": "Gated: accept its license on Hugging Face and run `hf auth login` first.",
    },
]

DATASETS = {
    "mbpp": {
        "label": "MBPP (474 train / 500 held-out)",
        "train": "data/mbpp_train.jsonl",
        "eval": "data/mbpp_test.jsonl",
    },
    "sample": {
        "label": "Toy problems (3, for checking the pipeline)",
        "train": "data/sample_problems.jsonl",
        "eval": "",
    },
}

# Form fields and the config keys they set. Types are enforced before validation.
FIELDS: dict[str, tuple[str, type]] = {
    "steps": ("steps", int),
    "batch_size": ("batch_size", int),
    "group_size": ("algo.group_size", int),
    "lr": ("algo.lr", float),
    "kl_coef": ("algo.kl_coef", float),
    "max_turns": ("env.max_turns", int),
    "temperature": ("policy.temperature", float),
    "max_new_tokens": ("policy.max_new_tokens", int),
    "lora_r": ("policy.lora_r", int),
    "eval_every": ("eval_every", int),
    "eval_size": ("eval_size", int),
    "save_every": ("save_every", int),
    "seed": ("seed", int),
}


class AppError(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    kind: str  # train | eval | prepare
    run: str
    proc: subprocess.Popen
    log_path: Path
    started: float = field(default_factory=time.time)
    stopped: bool = False

    @property
    def status(self) -> str:
        code = self.proc.poll()
        if code is None:
            return "running"
        if self.stopped:
            return "stopped"
        return "finished" if code == 0 else "failed"


class App:
    """Run bookkeeping shared by all request threads."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.runs_dir = self.root / "runs"
        self.logs_dir = self.runs_dir / ".ui"
        self.jobs: dict[str, Job] = {}  # key: f"{kind}:{run}"
        self.lock = threading.Lock()

    # ------------------------------------------------------------ queries
    def options(self) -> dict[str, Any]:
        configs = sorted(p.name for p in (self.root / "configs").glob("*.json"))
        datasets = [
            {"key": k, "label": d["label"], "ready": (self.root / d["train"]).exists()}
            for k, d in DATASETS.items()
        ]
        default = "mac_qwen05b.json" if "mac_qwen05b.json" in configs else configs[0]
        base = json.loads((self.root / "configs" / default).read_text())
        defaults = {key: _get(base, path) for key, (path, _) in FIELDS.items()}
        return {
            "models": MODELS,
            "configs": configs,
            "default_config": default,
            "datasets": datasets,
            "defaults": defaults,
            "busy": self._active_job() is not None or self._outside_run() is not None,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        names = {p.name for p in discover_runs(self.runs_dir)}
        with self.lock:
            names |= {j.run for j in self.jobs.values() if j.kind == "train"}
        runs = [self._summary(n) for n in names if NAME_RE.match(n)]
        return sorted(runs, key=lambda r: r["updated"] or 0, reverse=True)

    def run_detail(self, name: str) -> dict[str, Any]:
        run = self._run_dir(name)
        if not run.exists() and self._job("train", name) is None:
            raise AppError(HTTPStatus.NOT_FOUND, f"no run named {name}")
        jobs = {}
        for kind in ("train", "eval"):
            job = self._job(kind, name)
            if job is not None:
                jobs[kind] = {"status": job.status, "log": _tail(job.log_path)}
        return {**load_run(run), **self._summary(name), "jobs": jobs}

    def episodes(self, name: str) -> list[dict[str, Any]]:
        return load_episodes(self._run_dir(name), self.root)

    def snapshot(self) -> dict[str, Any]:
        """Everything the page needs to work read-only, without a server."""
        runs = self.list_runs()
        return {
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "runs": runs,
            "details": {r["name"]: self.run_detail(r["name"]) for r in runs},
            "episodes": {r["name"]: self.episodes(r["name"]) for r in runs},
        }

    # ------------------------------------------------------------ actions
    def start_run(self, payload: dict[str, Any]) -> str:
        name = str(payload.get("name", "")).strip()
        if not NAME_RE.match(name):
            raise AppError(
                HTTPStatus.BAD_REQUEST,
                "run name: letters, digits, '.', '_' or '-' only (max 64 characters)",
            )
        base = str(payload.get("base_config", "mac_qwen05b.json"))
        base_path = self.root / "configs" / base
        if base_path.parent != self.root / "configs" or not base_path.is_file():
            raise AppError(HTTPStatus.BAD_REQUEST, f"unknown base config: {base}")
        dataset = DATASETS.get(str(payload.get("dataset", "mbpp")))
        if dataset is None:
            raise AppError(HTTPStatus.BAD_REQUEST, "unknown dataset")
        if not (self.root / dataset["train"]).exists():
            raise AppError(
                HTTPStatus.CONFLICT, "MBPP is not downloaded yet: use 'Download MBPP' first"
            )

        overrides: dict[str, Any] = {
            "output_dir": f"runs/{name}",
            "dataset_path": dataset["train"],
            "eval_dataset_path": dataset["eval"],
        }
        model = str(payload.get("model", "")).strip()
        if model:
            overrides["policy.kind"] = "hf"
            overrides["policy.model_name"] = model
        for key, (path, typ) in FIELDS.items():
            if payload.get(key) not in (None, ""):
                try:
                    overrides[path] = typ(payload[key])
                except (TypeError, ValueError):
                    raise AppError(HTTPStatus.BAD_REQUEST, f"{key} must be a number") from None
        if not dataset["eval"]:
            overrides["eval_every"] = 0
        try:
            cfg = load_config(base_path, overrides)
        except ConfigError as e:
            raise AppError(HTTPStatus.BAD_REQUEST, str(e)) from None

        run_dir = self._run_dir(name)
        overwrite = bool(payload.get("overwrite"))
        if (run_dir / "metrics.jsonl").exists() and not overwrite:
            raise AppError(HTTPStatus.CONFLICT, f"a run named {name} already exists")

        cfg_path = self.logs_dir / f"{name}.config.json"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg.to_dict(), indent=2))
        args = ["train", "--config", str(cfg_path), "--ui", "plain"]
        if overwrite:
            args.append("--overwrite")
        self._launch("train", name, args)
        return name

    def stop(self, name: str) -> None:
        for kind in ("train", "eval"):
            job = self._job(kind, name)
            if job is not None and job.status == "running":
                job.stopped = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(job.proc.pid, signal.SIGINT)  # lets the run close its logs
                return
        raise AppError(HTTPStatus.CONFLICT, "nothing is running for this run")

    def evaluate(self, name: str) -> None:
        run = self._run_dir(name)
        if not (run / "final").exists():
            raise AppError(HTTPStatus.CONFLICT, "the run has no final checkpoint yet")
        self._launch("eval", name, ["eval", "--run", str(run), "--baseline"])

    def delete(self, name: str, confirm: str) -> None:
        """Remove a run folder for good. The caller must repeat the run's name."""
        run = self._run_dir(name)
        if confirm != name:
            raise AppError(HTTPStatus.BAD_REQUEST, "confirm must repeat the run name")
        if run.is_symlink() or not run.is_dir() or run.resolve().parent != self.runs_dir:
            raise AppError(HTTPStatus.NOT_FOUND, f"no run named '{name}'")
        with self.lock:
            if (
                any(j.run == name and j.status == "running" for j in self.jobs.values())
                or self._summary(name)["status"] == "running"
            ):
                raise AppError(
                    HTTPStatus.CONFLICT, f"'{name}' is still running; stop it before deleting"
                )
            shutil.rmtree(run)
            for key in [k for k, j in self.jobs.items() if j.run == name]:
                del self.jobs[key]
            for suffix in ("config.json", "train.log", "eval.log"):
                (self.logs_dir / f"{name}.{suffix}").unlink(missing_ok=True)

    def prepare_mbpp(self) -> None:
        script = self.root / "scripts" / "prepare_mbpp.py"
        self._launch("prepare", "mbpp", [], script=script)

    # ------------------------------------------------------------ internals
    def _outside_run(self) -> str | None:
        """A run that is training without being one of this app's jobs, if any."""
        for run in discover_runs(self.runs_dir):
            if (
                self._job("train", run.name) is None
                and self._summary(run.name)["status"] == "running"
            ):
                return run.name
        return None

    def _launch(self, kind: str, run: str, args: list[str], script: Path | None = None) -> None:
        with self.lock:
            active = self._active_job()
            if active is not None:
                raise AppError(
                    HTTPStatus.CONFLICT,
                    f"busy: {active.kind} for '{active.run}' is still running "
                    "(one job at a time, to keep the GPU free)",
                )
            outside = self._outside_run()
            if kind != "prepare" and outside is not None:
                raise AppError(
                    HTTPStatus.CONFLICT,
                    f"busy: '{outside}' is training (started outside the web app); "
                    "wait for it to finish",
                )
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.logs_dir / f"{run}.{kind}.log"
            cmd = (
                [sys.executable, str(script)]
                if script
                else [sys.executable, "-m", "coding_agent_rl.cli", *args]
            )
            with log_path.open("w") as log:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                    start_new_session=True,
                )
            self.jobs[f"{kind}:{run}"] = Job(kind, run, proc, log_path)

    def _active_job(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status == "running"), None)

    def _job(self, kind: str, run: str) -> Job | None:
        return self.jobs.get(f"{kind}:{run}")

    def _run_dir(self, name: str) -> Path:
        if not NAME_RE.match(name):
            raise AppError(HTTPStatus.BAD_REQUEST, "invalid run name")
        return self.runs_dir / name

    def _summary(self, name: str) -> dict[str, Any]:
        run = self.runs_dir / name
        cfg = read_config(run)
        train, evals = load_metrics(run)
        job = self._job("train", name)
        metrics = run / "metrics.jsonl"
        if job is not None:
            status = job.status
        elif (run / "final").exists():
            status = "finished"
        elif metrics.exists() and time.time() - metrics.stat().st_mtime < ACTIVE_WINDOW_S:
            # Started outside the web app (CLI or a script) and still writing metrics.
            status = "running"
        else:
            status = "incomplete"
        policy = cfg.get("policy") or {}
        return {
            "name": name,
            "status": status,
            "model": policy.get("model_name") or policy.get("kind", ""),
            "step": train[-1]["step"] if train else 0,
            "steps": cfg.get("steps"),
            "baseline": evals[0]["within"] if evals else None,
            "latest": evals[-1]["within"] if evals else None,
            "updated": metrics.stat().st_mtime
            if metrics.exists()
            else (job.started if job else None),
        }


# A run started outside the web app counts as running while its metrics.jsonl keeps
# changing. Steps take about a minute and in-training evaluation a few, so 10 minutes
# of silence means it has stopped.
ACTIVE_WINDOW_S = 600


def _get(d: dict[str, Any], dotted: str) -> Any:
    for part in dotted.split("."):
        d = d.get(part, {}) if isinstance(d, dict) else {}
    return d if d != {} else None


def _tail(path: Path, n: int = 6000) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()[-n:].decode("utf-8", errors="replace")
    return data.split("\n", 1)[-1] if len(data) == n else data


# ---------------------------------------------------------------- HTTP layer
def make_handler(app: App, allowed_hosts: set[str]) -> type[BaseHTTPRequestHandler]:
    page = read_page().encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "car-ui"

        def log_message(self, format: str, *args: Any) -> None:  # quiet access log
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            body = json.dumps(json_safe(obj), allow_nan=False).encode()
            self._send(status, body, "application/json")

        def _guard(self) -> bool:
            # Reject requests addressed to another host name (DNS rebinding).
            host = (self.headers.get("Host") or "").split(":")[0]
            if host not in allowed_hosts:
                self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._guard():
                return
            path = urlparse(self.path).path  # route first, then decode the run name
            try:
                if path == "/":
                    self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
                elif path == "/api/options":
                    self._json(HTTPStatus.OK, app.options())
                elif path == "/api/runs":
                    self._json(HTTPStatus.OK, app.list_runs())
                elif m := re.fullmatch(r"/api/runs/([^/]+)/episodes", path):
                    self._json(HTTPStatus.OK, app.episodes(unquote(m.group(1))))
                elif m := re.fullmatch(r"/api/runs/([^/]+)", path):
                    self._json(HTTPStatus.OK, app.run_detail(unquote(m.group(1))))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except AppError as e:
                self._json(e.status, {"error": str(e)})
            except FileNotFoundError as e:
                self._json(HTTPStatus.NOT_FOUND, {"error": str(e)})

        def do_POST(self) -> None:
            if not self._guard():
                return
            # Requiring a JSON body forces a CORS preflight, which this server never
            # approves, so other web pages cannot trigger actions here.
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected JSON"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/runs":
                    self._json(HTTPStatus.CREATED, {"name": app.start_run(payload)})
                elif path == "/api/prepare-mbpp":
                    app.prepare_mbpp()
                    self._json(HTTPStatus.ACCEPTED, {"ok": True})
                elif m := re.fullmatch(r"/api/runs/([^/]+)/delete", path):
                    app.delete(unquote(m.group(1)), str(payload.get("confirm", "")))
                    self._json(HTTPStatus.OK, {"ok": True})
                elif m := re.fullmatch(r"/api/runs/([^/]+)/(stop|eval)", path):
                    name, action = unquote(m.group(1)), m.group(2)
                    app.stop(name) if action == "stop" else app.evaluate(name)
                    self._json(HTTPStatus.ACCEPTED, {"ok": True})
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except AppError as e:
                self._json(e.status, {"error": str(e)})

    return Handler


def read_page() -> str:
    return resources.files("coding_agent_rl.webapp").joinpath("index.html").read_text()


def export_snapshot(root: str | Path = ".", out: str | Path | None = None) -> Path:
    """Write the site as one read-only HTML file with all run data embedded."""
    app = App(Path(root))
    if not app.list_runs():
        raise FileNotFoundError(f"no runs under {app.runs_dir}")
    blob = json.dumps(json_safe(app.snapshot()), allow_nan=False).replace("</", "<\\/")
    marker = '<script id="snapshot" type="application/json">null</script>'
    page = read_page()
    assert marker in page
    html = page.replace(marker, f'<script id="snapshot" type="application/json">{blob}</script>')
    out_path = Path(out) if out else app.runs_dir / "site.html"
    out_path.write_text(html)
    return out_path


def make_server(root: str | Path = ".", port: int = 8765) -> tuple[ThreadingHTTPServer, App]:
    """Create (but do not start) the server, bound to 127.0.0.1."""
    app = App(Path(root))
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, {"127.0.0.1", "localhost"}))
    server.daemon_threads = True
    return server, app


def serve(root: str | Path = ".", port: int = 8765, open_browser: bool = True) -> None:
    server, app = make_server(root, port)
    url = f"http://localhost:{server.server_address[1]}"
    print(f"car ui running at {url}  (Ctrl+C to quit; running jobs keep going)")
    if open_browser:
        import webbrowser

        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        running = [j for j in app.jobs.values() if j.status == "running"]
        if running:
            print("still running: " + ", ".join(f"{j.kind} {j.run}" for j in running))
