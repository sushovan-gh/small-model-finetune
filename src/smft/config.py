"""Shared experiment settings, pinned so every arm uses the same task and split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
# Include vocabulary files for compatibility with the Qwen tokenizer.
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "LICENSE",
)
BASE_DIR = ROOT / "artifacts" / "base"
ADAPTER_DIR = ROOT / "artifacts" / "adapter"
PUBLISHED_ADAPTER_DIR = ROOT / "adapters" / "lora"


def inference_adapter_dir() -> Path:
    # A local training result takes precedence over the adapter shipped with the repo.
    if ADAPTER_DIR.exists() or not PUBLISHED_ADAPTER_DIR.exists():
        return ADAPTER_DIR
    return PUBLISHED_ADAPTER_DIR
MERGED_DIR = ROOT / "artifacts" / "merged"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
OLLAMA_MODEL = "qwen2.5:7b-instruct"
SEED = 42
MAX_NEW_TOKENS = 96
# Leave one core for the operating system and other processes on the shared machine.
THREADS = 7


@dataclass(frozen=True)
class TrainConfig:
    """Defaults sized for roughly one to two hours on an eight-core CPU."""

    train_examples: int = 320
    validation_examples: int = 32
    epochs: int = 2
    max_length: int = 256
    micro_batch: int = 2
    grad_accum: int = 4
    learning_rate: float = 3e-4
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    warmup_ratio: float = 0.05
    eval_every: int = 20
    seed: int = SEED
