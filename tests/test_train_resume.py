"""Optional integration test using a tiny randomly initialized local model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="training dependencies are not installed")
pytest.importorskip("transformers", reason="training dependencies are not installed")
pytest.importorskip("peft", reason="training dependencies are not installed")


class TinyTokenizer:
    """Minimal tokenizer that produces short sequences for the tiny model."""

    pad_token_id = 0

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Expose the user message as the rendered prompt."""
        return messages[-1]["content"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Map text to a few deterministic token IDs."""
        return [1 + ord(c) % 30 for c in text[:6]]


def test_training_resumes_identically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted run followed by resume must match uninterrupted training."""
    import transformers

    from smft import train as tr
    from smft.config import TrainConfig

    def new_model(*args: Any, **kwargs: Any) -> Any:
        """Create a tiny causal model without downloading weights."""
        cfg = transformers.Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        )
        return transformers.Qwen2ForCausalLM(cfg)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: TinyTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", new_model)

    cfg = TrainConfig(train_examples=8, validation_examples=2, epochs=2, micro_batch=2,
                      grad_accum=1, max_length=64, dropout=0.1, eval_every=2)
    full_adapter = tmp_path / "full" / "adapter"
    resumed_adapter = tmp_path / "resumed" / "adapter"
    tr.train(cfg, adapter_dir=full_adapter, results_dir=tmp_path / "full-results")

    original = tr.learning_rate

    def interrupt(step: int, *args: Any) -> float:
        """Simulate a process failure during the third optimizer step."""
        if step == 2:
            raise RuntimeError("simulated interruption")
        return original(step, *args)

    monkeypatch.setattr(tr, "learning_rate", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        tr.train(cfg, resume=True, adapter_dir=resumed_adapter, results_dir=tmp_path / "resumed-results")
    monkeypatch.setattr(tr, "learning_rate", original)
    summary = tr.train(cfg, resume=True, adapter_dir=resumed_adapter, results_dir=tmp_path / "resumed-results")

    from safetensors.torch import load_file

    a = load_file(full_adapter / "adapter_model.safetensors")
    b = load_file(resumed_adapter / "adapter_model.safetensors")
    assert set(a) == set(b)
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-6), key

    def losses(directory: str) -> list[str]:
        """Compare loss values while ignoring timing columns."""
        import csv

        with (tmp_path / directory / "training_loss.csv").open() as handle:
            return [f"{r['step']}:{r['kind']}:{r['loss']}" for r in csv.DictReader(handle)]

    assert losses("full-results") == losses("resumed-results")
    import json

    saved_config = json.loads((resumed_adapter / "adapter_config.json").read_text())
    assert saved_config["base_model_name_or_path"] == tr.MODEL_ID
    assert saved_config["revision"] == tr.MODEL_REVISION
    exported = tmp_path / "exported-results"
    tr.train(cfg, resume=True, adapter_dir=resumed_adapter, results_dir=exported)
    assert (exported / "training_loss.csv").read_text() == (
        tmp_path / "resumed-results" / "training_loss.csv"
    ).read_text()
    again = tr.train(cfg, resume=True, adapter_dir=resumed_adapter, results_dir=tmp_path / "resumed-results")
    assert again["adapter_sha256"] == summary["adapter_sha256"]
