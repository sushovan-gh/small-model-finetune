"""Run each comparison arm on the same held-out examples, with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from smft.backends import Backend, HFBackend, MemoryMonitor, OllamaBackend, wait_for_ollama
from smft.config import (
    DATA_DIR,
    MAX_NEW_TOKENS,
    MERGED_DIR,
    MODEL_REVISION,
    OLLAMA_MODEL,
    RESULTS_DIR,
    THREADS,
    inference_adapter_dir,
)
from smft.data import Example, dataset_hash, read_split
from smft.prompts import ARMS, SHORT, SPEC, build_messages
from smft.storage import write_json

TEST_SPLITS = ("test", "test_shifted")


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read checkpointed predictions, repairing only an incomplete final write."""
    if not path.exists():
        return []
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        # A crash can interrupt the last append. Earlier complete rows remain valid.
        cut = content.rfind(b"\n") + 1
        content = content[:cut]
        path.write_bytes(content)
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line]


def run_arm(
    name: str,
    backend: Backend,
    examples: list[Example],
    demos: list[Example],
    out: Path,
    fingerprint: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate one arm, saving every response before moving to the next request."""
    arm = ARMS[name]
    run_dir = out / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{name}.jsonl"
    meta_path = run_dir / f"{name}.meta.json"
    previous: dict[str, Any] = {}
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint:
            raise ValueError(f"{name}: existing results use different settings; choose another --out")
    elif path.exists():
        raise ValueError(f"{name}: predictions exist without metadata")
    records = read_records(path)
    done = {row["id"] for row in records}
    write_json(meta_path, {**previous, "fingerprint": fingerprint, "complete": False})

    pending = [ex for ex in examples if ex.id not in done]
    peak = float(previous.get("peak_ram_mb", 0.0))
    with MemoryMonitor(backend) as monitor:
        if pending:
            # Warm up with a demonstration to exclude model initialization from latency.
            backend.generate(build_messages(demos[0], arm, demos))
        with path.open("a", encoding="utf-8") as handle:
            for index, ex in enumerate(pending, 1):
                prediction = backend.generate(build_messages(ex, arm, demos))
                row = {
                    "id": ex.id,
                    "split": ex.split,
                    "target": ex.target,
                    **prediction.to_dict(),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                records.append(row)
                print(f"{name}: {index}/{len(pending)} {ex.id} {prediction.latency_s:.2f}s", flush=True)
            monitor.sample()
    peak = max(peak, monitor.peak / 1e6)
    resources = backend.resources()
    complete = {ex.id for ex in examples} == {row["id"] for row in records}
    write_json(
        meta_path,
        {
            "fingerprint": fingerprint,
            "complete": complete,
            "peak_ram_mb": peak,
            **resources,
            "device": "cpu",
            "platform": platform.platform(),
        },
    )
    return records


def fingerprint(name: str, data_dir: Path, limit: int | None) -> dict[str, Any]:
    """Bind saved predictions to the exact data, prompts, weights and decoding settings."""
    from smft.train import file_hash

    arm = ARMS[name]
    weights_hash: str | None = None
    if arm.weights in {"adapter", "merged"}:
        adapter_dir = inference_adapter_dir()
        metadata = (adapter_dir if arm.weights == "adapter" else MERGED_DIR) / "training.json"
        training = json.loads(metadata.read_text(encoding="utf-8"))
        if training["dataset_sha256"] != dataset_hash(data_dir):
            raise ValueError("adapter was trained with a different dataset")
        weights_hash = str(training["adapter_sha256"])
        if arm.weights == "adapter" and file_hash(adapter_dir / "adapter_model.safetensors") != weights_hash:
            raise ValueError("adapter weights do not match training metadata")
    return {
        "arm": name,
        "settings": asdict(arm),
        "dataset_sha256": dataset_hash(data_dir),
        "model_revision": MODEL_REVISION if arm.backend == "hf" else OLLAMA_MODEL,
        "adapter_sha256": weights_hash,
        "system_prompt": SPEC if arm.full_prompt else SHORT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "threads": THREADS,
        "limit": limit,
    }


def worker(name: str, out: Path, data_dir: Path, limit: int | None) -> None:
    """Load a single arm inside an isolated process for meaningful memory measurements."""
    demos = read_split("demos", data_dir)
    examples: list[Example] = []
    for split in TEST_SPLITS:
        rows = read_split(split, data_dir)
        examples.extend(rows[:limit] if limit is not None else rows)
    fp = fingerprint(name, data_dir, limit)
    arm = ARMS[name]
    start = time.perf_counter()
    if arm.backend == "ollama":
        wait_for_ollama()
    backend: Backend = HFBackend(arm.weights) if arm.backend == "hf" else OllamaBackend()
    try:
        run_arm(name, backend, examples, demos, out, fp)
    finally:
        backend.close()
    print(f"{name}: worker finished in {time.perf_counter() - start:.1f}s", flush=True)


def main() -> None:
    """Launch selected arms sequentially so they do not compete for CPU or memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS),
                        default=[name for name, arm in ARMS.items() if not arm.optional])
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--limit", type=int, help="limit examples per test split for a pilot")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        if args.out.resolve() == RESULTS_DIR.resolve():
            parser.error("use a separate --out directory for limited pilot evaluations")
    if args.worker:
        worker(args.arms[0], args.out, args.data, args.limit)
        return
    for name in args.arms:
        meta_path = args.out / "runs" / f"{name}.meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("complete"):
                if meta["fingerprint"] != fingerprint(name, args.data, args.limit):
                    raise ValueError(f"{name}: existing results use different settings; choose another --out")
                records = read_records(args.out / "runs" / f"{name}.jsonl")
                expected = []
                for split in TEST_SPLITS:
                    rows = read_split(split, args.data)
                    expected.extend(ex.id for ex in (rows[: args.limit] if args.limit is not None else rows))
                if [row["id"] for row in records] != expected:
                    raise ValueError(f"{name}: completed run has missing or unexpected predictions")
                print(f"{name}: already complete; skipping.", flush=True)
                continue
        if ARMS[name].backend == "ollama":
            wait_for_ollama()
        command = [
            sys.executable, "-m", "smft.evaluate", "--worker", "--arms", name,
            "--out", str(args.out.resolve()), "--data", str(args.data.resolve()),
        ]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
