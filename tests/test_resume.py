"""Offline checks for resuming evaluation and recovering from Ollama restarts."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from smft import backends, evaluate
from smft.data import write_dataset
from smft.storage import write_json


def test_completed_evaluation_does_not_launch_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip a completed arm, but reject it if its saved settings changed."""
    data = tmp_path / "data"
    write_dataset(data)
    out = tmp_path / "results"
    fp = evaluate.fingerprint("base_zero", data, None)
    meta = out / "runs" / "base_zero.meta.json"
    write_json(meta, {"complete": True, "fingerprint": fp})
    import json

    rows = evaluate.read_split("test", data) + evaluate.read_split("test_shifted", data)
    (out / "runs" / "base_zero.jsonl").write_text(
        "".join(json.dumps({"id": row.id}) + chr(10) for row in rows)
    )

    def fail(*args: Any, **kwargs: Any) -> None:
        """Fail if a completed arm unnecessarily starts a model process."""
        raise AssertionError("worker should not start")

    monkeypatch.setattr(evaluate.subprocess, "run", fail)
    monkeypatch.setattr(sys, "argv", [
        "evaluate", "--arms", "base_zero", "--out", str(out), "--data", str(data),
    ])
    evaluate.main()
    write_json(meta, {"complete": True, "fingerprint": {**fp, "threads": -1}})
    with pytest.raises(ValueError, match="different settings"):
        evaluate.main()


def test_ollama_retries_connection_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry a request interrupted by a local service restart."""
    monkeypatch.setitem(sys.modules, "psutil", ModuleType("psutil"))
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        """Fail the first connection and answer the second request."""
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("restarting", request=request)
        return httpx.Response(200, json={"message": {"content": "{}"}, "eval_count": 1})

    waited: list[str] = []
    monkeypatch.setattr(backends, "wait_for_ollama", lambda url: waited.append(url))
    monkeypatch.setattr(backends.time, "sleep", lambda seconds: None)
    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    backend = backends.OllamaBackend(client=client)
    try:
        assert backend.generate([{"role": "user", "content": "hello"}]).text == "{}"
    finally:
        backend.close()
    assert calls == 2
    assert waited == ["http://127.0.0.1:11434"]
