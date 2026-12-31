"""Offline evaluation, scoring, reporting and HTTP tests using tiny fakes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from smft.backends import OllamaBackend, Prediction, local_url, ollama_disk_bytes
from smft.data import compact, generate
from smft.evaluate import read_records, run_arm
from smft.report import aggregate, build_report
from smft.scoring import score
from smft.storage import write_csv
from smft.train import learning_rate

GOLD = {"booking": "BK-1234", "dept": "PAY", "priority": 1, "refund": False}


class FakeBackend:
    """Return the expected answer for most inputs and a malformed answer for one."""

    def __init__(self) -> None:
        """Map inputs to labels without loading any model."""
        self.calls = 0
        self.answers = {ex.text: compact(ex.target) for rows in generate().values() for ex in rows}
        self.bad = generate()["test"][1].text

    def generate(self, messages: list[dict[str, str]]) -> Prediction:
        """Produce a deterministic fake prediction."""
        self.calls += 1
        text = messages[-1]["content"]
        answer = "not json" if text == self.bad else self.answers[text]
        return Prediction(answer, 10, 5, 0.5, 4, 0.4, False)

    def resources(self) -> dict[str, Any]:
        """Provide test-only resource values."""
        return {"runtime": "fake", "precision": "none", "disk_mb": 1.0, "adapter_mb": 0.0}

    def memory_bytes(self) -> int:
        """Provide a fixed memory reading."""
        return 1000

    def close(self) -> None:
        """No resources are held by the fake."""


def test_strict_scoring() -> None:
    """Whitespace and key order do not affect semantic exact match."""
    text = json.dumps(dict(reversed(list(GOLD.items()))))
    result = score("  " + text + "\n", GOLD)
    assert result["exact_match"] and result["schema_valid"] and result["json_valid"]


@pytest.mark.parametrize("text", ["", "oops", '{"priority": 1, "priority": 1}', '{"x": NaN}'])
def test_invalid_json(text: str) -> None:
    """Invalid or ambiguous JSON receives no credit for missing fields."""
    result = score(text, GOLD)
    assert not result["json_valid"]
    assert not result["exact_match"]
    assert all(v["fn"] == 1 for v in result["fields"].values())


def test_partial_fenced_and_wrong_types() -> None:
    """Keep formatting failures separate and reject type-confused values."""
    fence = chr(96) * 3
    fenced = score(fence + "json\n" + compact(GOLD) + "\n" + fence, GOLD)
    assert not fenced["exact_match"] and fenced["lenient_exact_match"]
    wrong = score(compact({**GOLD, "priority": True, "refund": 0}), GOLD)
    assert not wrong["schema_valid"] and not wrong["exact_match"]
    assert wrong["fields"]["priority"] == {"tp": 0, "fp": 1, "fn": 1}
    extra = score(compact({**GOLD, "other": 1}), GOLD)
    assert not extra["exact_match"] and extra["extra_fields"] == 1
    assert not score("[]", GOLD)["exact_match"]


def test_evaluation_resumes_and_reports(tmp_path: Path) -> None:
    """Exercise the full evaluation-to-report path without models or network."""
    data = generate()
    examples = data["test"][:2] + data["test_shifted"][:2]
    fp = {"dataset_sha256": "test", "adapter_sha256": None}
    for arm in ("base_zero", "lora"):
        backend = FakeBackend()
        rows = run_arm(arm, backend, examples, data["demos"], tmp_path, fp)
        assert len(rows) == 4
        assert backend.calls == 5  # Four measured requests plus one warmup.
        metrics, fields = aggregate(rows)
        assert metrics["exact_match"] == 0.75
        assert fields["dept"] == pytest.approx(6 / 7)
        run_arm(arm, backend, examples, data["demos"], tmp_path, fp)
        assert backend.calls == 5
        with pytest.raises(ValueError, match="different settings"):
            run_arm(arm, backend, examples, data["demos"], tmp_path, {"changed": True})
    write_csv(tmp_path / "training_loss.csv", [
        {"step": 1, "kind": "train", "loss": 1.0},
        {"step": 1, "kind": "validation", "loss": 0.9},
    ])
    table = build_report(tmp_path)
    assert "75.0%" in table
    for name in ("summary.csv", "per_field_f1.csv", "paired_comparison.csv",
                 "accuracy.png", "accuracy_vs_latency.png", "training_loss.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_recovers_interrupted_checkpoint(tmp_path: Path) -> None:
    """Discard only a truncated final record left by an interrupted append."""
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id":')
    assert read_records(path) == [{"id": "a"}]


def test_report_requires_results(tmp_path: Path) -> None:
    """Never create a report when there are no measurements."""
    with pytest.raises(ValueError, match="no completed"):
        build_report(tmp_path)


def test_ollama_uses_local_mock_transport(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check the Ollama payload and parse its response without contacting a server."""
    monkeypatch.setitem(sys.modules, "psutil", ModuleType("psutil"))
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        """Capture the request and return a minimal Ollama response."""
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={
            "message": {"content": compact(GOLD)},
            "prompt_eval_count": 20,
            "eval_count": 10,
            "eval_duration": 2_000_000_000,
            "done_reason": "stop",
        })

    client = httpx.Client(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler))
    backend = OllamaBackend(client=client)
    try:
        result = backend.generate([{"role": "user", "content": "hello"}])
    finally:
        backend.close()
    assert result.output_tokens == 10 and result.decode_s == 2.0
    assert captured["model"] == "qwen2.5:7b-instruct"
    assert captured["options"]["temperature"] == 0
    assert "format" not in captured
    with pytest.raises(ValueError):
        local_url("https://example.com")

    manifest = tmp_path / "manifests/registry.ollama.ai/library/qwen2.5/7b-instruct"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "config": {"digest": "a", "size": 3},
        "layers": [{"digest": "b", "size": 10}, {"digest": "b", "size": 10}],
    }))
    assert ollama_disk_bytes(tmp_path) == 13


def test_learning_rate_schedule() -> None:
    """Warmup reaches the peak and subsequent steps decay."""
    values = [learning_rate(i, 100, 0.001, 0.05) for i in range(100)]
    assert values[4] == pytest.approx(0.001)
    assert values[0] < values[4]
    assert values[-1] < values[10]
    assert all(v > 0 for v in values)
