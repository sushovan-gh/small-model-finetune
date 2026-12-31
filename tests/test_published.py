"""Verify the shipped adapter and reproduce the published scores offline."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from smft import config
from smft.report import aggregate

ROOT = config.ROOT


def test_published_adapter_is_portable_and_matches_results() -> None:
    """The bundled weights must be exactly those used by the recorded evaluation."""
    directory = config.PUBLISHED_ADAPTER_DIR
    digest = hashlib.sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest()
    training = json.loads((directory / "training.json").read_text())
    run = json.loads((ROOT / "results" / "runs" / "lora.meta.json").read_text())
    adapter = json.loads((directory / "adapter_config.json").read_text())
    assert digest == training["adapter_sha256"] == run["fingerprint"]["adapter_sha256"]
    assert adapter["base_model_name_or_path"] == config.MODEL_ID
    assert adapter["revision"] == config.MODEL_REVISION


def test_inference_prefers_local_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh clone can use the bundled adapter; retraining overrides it."""
    local = tmp_path / "adapter"
    monkeypatch.setattr(config, "ADAPTER_DIR", local)
    assert config.inference_adapter_dir() == config.PUBLISHED_ADAPTER_DIR
    local.mkdir()
    assert config.inference_adapter_dir() == local


def test_published_scores_match_raw_predictions() -> None:
    """All five recorded arms cover both test splits and reproduce the summary."""
    with (ROOT / "results" / "summary.csv").open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 15
    for row in summary:
        path = ROOT / "results" / "runs" / f"{row['arm']}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if row["split"] != "all":
            records = [record for record in records if record["split"] == row["split"]]
        metrics, _ = aggregate(records)
        for key in ("exact_match", "lenient_exact_match", "json_valid", "field_f1_micro"):
            assert metrics[key] == pytest.approx(float(row[key]))


def test_benchmark_launcher_uses_configurable_lock(tmp_path: Path) -> None:
    """Run the launcher with a fake interpreter to check locking without model work."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / "bin").mkdir()
    script = repo / "scripts" / "run_benchmark.sh"
    script.write_text((ROOT / "scripts" / "run_benchmark.sh").read_text())
    fake = repo / ".venv" / "bin" / "python"
    fake.write_text('#!/usr/bin/env bash\necho "$*" >> calls.txt\n')
    curl = repo / "bin" / "curl"
    curl.write_text('#!/usr/bin/env bash\nexit 0\n')
    fake.chmod(0o755)
    curl.chmod(0o755)
    lock = tmp_path / "custom.lock"
    env = {
        **os.environ,
        "BENCH_LOCK_FILE": str(lock),
        "PATH": f"{repo / 'bin'}:{os.environ['PATH']}",
    }
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    assert lock.exists()
    calls = (repo / "calls.txt").read_text().splitlines()
    assert calls[0] == "-m smft.train --resume --results results/fresh"
    assert calls[1] == "-m smft.evaluate --arms base_zero base_few lora --out results/fresh"
    assert "-m smft.report --out results/fresh" in calls
