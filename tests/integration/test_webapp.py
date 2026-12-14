"""The web app: launch a real (stub-policy) training run over HTTP and watch it finish."""

import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from coding_agent_rl.webapp import make_server

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(tmp_path):
    for d in ("configs", "data", "scripts"):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("mbpp_*"))
    srv, _ = make_server(tmp_path, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


def call(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers={**h, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_start_and_finish_run(server):
    url, root = server
    status, opts = call(url + "/api/options")
    assert status == 200 and opts["models"]
    status, body = call(
        url + "/api/runs",
        {"name": "web1", "base_config": "debug.json", "dataset": "sample", "model": "", "steps": 2},
    )
    assert status == 201, body
    for _ in range(100):
        _, d = call(url + "/api/runs/web1")
        if d["status"] != "running":
            break
        time.sleep(0.2)
    assert d["status"] == "finished", d["jobs"]["train"]["log"]
    assert d["step"] == 2 and (root / "runs/web1/metrics.jsonl").exists()
    _, runs = call(url + "/api/runs")
    assert [r["name"] for r in runs] == ["web1"]
    status, _ = call(
        url + "/api/runs", {"name": "web1", "base_config": "debug.json", "dataset": "sample"}
    )
    assert status == 409  # no silent overwrite

    # Deleting needs the name repeated, and removes the folder and the run's logs.
    assert call(url + "/api/runs/web1/delete", {})[0] == 400
    assert call(url + "/api/runs/nope/delete", {"confirm": "nope"})[0] == 404
    assert call(url + "/api/runs/..%2Fetc/delete", {"confirm": "../etc"})[0] == 400
    assert call(url + "/api/runs/web1/delete", {"confirm": "web1"}) == (200, {"ok": True})
    assert not (root / "runs/web1").exists()
    assert not list((root / "runs/.ui").glob("web1.*"))
    assert call(url + "/api/runs")[1] == []


def test_refuses_to_delete_a_running_run(server):
    url, root = server
    run = root / "runs/live"
    run.mkdir(parents=True)
    (run / "metrics.jsonl").write_text('{"step": 1, "reward_mean": 0.5}\n')  # fresh: running
    status, body = call(url + "/api/runs/live/delete", {"confirm": "live"})
    assert status == 409 and "running" in body["error"]
    assert run.exists()


def test_rejects_bad_input(server):
    url, _ = server
    assert call(url + "/api/runs", {"name": "../x", "dataset": "sample"})[0] == 400
    assert call(url + "/api/runs", {"name": "ok", "base_config": "../pyproject.toml"})[0] == 400
    status, body = call(
        url + "/api/runs",
        {"name": "ok", "base_config": "debug.json", "dataset": "sample", "group_size": 1},
    )
    assert status == 400 and "group_size" in body["error"]
    assert call(url + "/api/runs", {"name": "ok", "dataset": "mbpp"})[0] == 409  # not downloaded
    assert call(url + "/api/runs/..%2Fetc")[0] == 400


def test_blocks_cross_site_requests(server):
    url, _ = server
    req = urllib.request.Request(
        url + "/api/runs",
        data=b"name=x",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 415
    assert call(url + "/api/runs", headers={"Host": "evil.example"})[0] == 403
