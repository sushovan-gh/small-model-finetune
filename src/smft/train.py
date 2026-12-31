"""Small custom LoRA training loop for CPU, avoiding Trainer and the datasets library."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import resource
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from smft.config import (
    ADAPTER_DIR,
    BASE_DIR,
    DATA_DIR,
    MODEL_ID,
    MODEL_REVISION,
    RESULTS_DIR,
    THREADS,
    TrainConfig,
)
from smft.data import dataset_hash, read_split
from smft.encoding import IGNORE, Encoded, collate, encode, make_batches


def file_hash(path: Path) -> str:
    """Hash large weight files incrementally without loading them into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def learning_rate(step: int, total: int, peak: float, warmup_ratio: float) -> float:
    """Linear warmup followed by linear decay; step is zero-based."""
    warmup = max(1, math.ceil(total * warmup_ratio))
    if step < warmup:
        return peak * (step + 1) / warmup
    remaining = total - step
    return peak * max(0.0, remaining / max(1, total - warmup))


def loss_sum(model: Any, rows: list[Encoded], pad_id: int) -> Any:
    """Sum next-token loss over answer tokens only.

    The Qwen vocabulary has about 152k entries. Projecting only answer positions
    through the output layer saves substantial CPU time and memory.
    """
    import torch

    batch = {k: torch.tensor(v, dtype=torch.long) for k, v in collate(rows, pad_id).items()}
    causal = model.get_base_model()
    hidden = causal.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    labels = batch["labels"][:, 1:]
    mask = labels != IGNORE
    logits = causal.get_output_embeddings()(hidden[:, :-1][mask])
    return torch.nn.functional.cross_entropy(logits.float(), labels[mask], reduction="sum")


def target_count(rows: list[Encoded]) -> int:
    """Count supervised tokens for correct weighting across microbatches."""
    return sum(label != IGNORE for row in rows for label in row.labels)


def save_adapter(model: Any, directory: Path) -> None:
    # Keep saved adapters portable by naming the base model instead of a local path.
    from smft.storage import write_json

    model.save_pretrained(directory, safe_serialization=True)
    path = directory / "adapter_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = MODEL_ID
    config["revision"] = MODEL_REVISION
    write_json(path, config)
    card = directory / "README.md"
    if card.exists():
        text = card.read_text(encoding="utf-8")
        original = model.peft_config["default"].base_model_name_or_path
        if original:
            text = text.replace(str(original), MODEL_ID)
        card.write_text(text, encoding="utf-8")


def train(
    cfg: TrainConfig,
    *,
    pilot: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    gradient_checkpointing: bool = False,
    adapter_dir: Path = ADAPTER_DIR,
    results_dir: Path = RESULTS_DIR,
    data_dir: Path = DATA_DIR,
    base_dir: Path = BASE_DIR,
) -> dict[str, Any]:
    """Train an adapter and select it using validation loss, never test data."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from smft.storage import write_csv, write_json

    if min(cfg.train_examples, cfg.validation_examples, cfg.epochs, cfg.micro_batch, cfg.grad_accum) < 1:
        raise ValueError("training sizes, epochs and batch sizes must be positive")
    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be combined")
    checkpoint_path = adapter_dir.with_name(adapter_dir.name + "-resume.pt")
    identity = json.loads(json.dumps({
        "config": asdict(cfg),
        "dataset_sha256": dataset_hash(data_dir),
        "revision": MODEL_REVISION,
        "gradient_checkpointing": gradient_checkpointing,
    }))
    if resume and not pilot and (adapter_dir / "training.json").exists():
        completed: dict[str, Any] = json.loads((adapter_dir / "training.json").read_text(encoding="utf-8"))
        if (
            completed["config"] != identity["config"]
            or completed["dataset_sha256"] != identity["dataset_sha256"]
            or completed["revision"] != identity["revision"]
            or completed["gradient_checkpointing"] != gradient_checkpointing
            or file_hash(adapter_dir / "adapter_model.safetensors") != completed["adapter_sha256"]
        ):
            raise ValueError("completed training does not match the requested run")
        # Repair the public summary if the process stopped between the two final writes.
        write_json(results_dir / "training_summary.json", completed)
        if not (results_dir / "training_loss.csv").exists() and checkpoint_path.exists():
            # A separate output directory also needs the loss history for its chart.
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError("training checkpoint does not match the requested run")
            write_csv(results_dir / "training_loss.csv", state["history"])
        print("Training already complete; skipping.", flush=True)
        return completed
    if not pilot and not resume and (adapter_dir.exists() or checkpoint_path.exists() or (results_dir / "training_loss.csv").exists()) and not overwrite:
        raise FileExistsError("training outputs already exist; pass --overwrite to replace them")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(THREADS)
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    train_rows = read_split("train", data_dir)
    val_rows = read_split("validation", data_dir)
    if cfg.train_examples > len(train_rows) or cfg.validation_examples > len(val_rows):
        raise ValueError("requested more examples than the dataset contains")
    encoded = [encode(tokenizer, ex, cfg.max_length) for ex in train_rows[: cfg.train_examples]]
    validation = [encode(tokenizer, ex, cfg.max_length) for ex in val_rows[: cfg.validation_examples]]

    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True)
    base.config.use_cache = False
    if gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            target_modules=list(cfg.target_modules),
            bias="none",
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    pad_id = int(tokenizer.pad_token_id)
    micro_per_epoch = math.ceil(len(encoded) / cfg.micro_batch)
    total_steps = cfg.epochs * math.ceil(micro_per_epoch / cfg.grad_accum)

    history: list[dict[str, Any]] = []
    results_dir.mkdir(parents=True, exist_ok=True)

    def record(step: int, kind: str, loss: float, lr: float, elapsed: float) -> None:
        history.append(
            {"step": step, "kind": kind, "loss": round(loss, 6), "learning_rate": lr, "elapsed_s": round(elapsed, 3)}
        )
        write_csv(results_dir / "training_loss.csv", history)
        print(f"{kind} step={step}/{total_steps} loss={loss:.4f} elapsed={elapsed:.1f}s", flush=True)

    def validate() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, len(validation), cfg.micro_batch):
                total += float(loss_sum(model, validation[start : start + cfg.micro_batch], pad_id))
        model.train()
        return total / target_count(validation)

    best_loss = math.inf
    best_step = 0
    best_weights: dict[str, Any] = {}
    elapsed_before = 0.0
    step = 0
    resumed_tokens = 0
    started = time.perf_counter()

    def adapter_state() -> dict[str, Any]:
        """Copy only trainable weights, keeping frequent checkpoints small."""
        return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

    def restore(weights: dict[str, Any]) -> None:
        """Restore saved adapter weights into the newly created model."""
        named = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if set(named) != set(weights):
            raise ValueError("checkpoint adapter parameters do not match the model")
        with torch.no_grad():
            for name, p in named.items():
                p.copy_(weights[name])

    def save_checkpoint(tokens: int) -> None:
        """Atomically save everything needed to continue after an optimizer step."""
        state = {
            "identity": identity,
            "step": step,
            "tokens": tokens,
            "weights": adapter_state(),
            "best_weights": best_weights,
            "best_loss": best_loss,
            "best_step": best_step,
            "optimizer": optimizer.state_dict(),
            "history": history,
            "elapsed": time.perf_counter() - started + elapsed_before,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        torch.save(state, temp)
        temp.replace(checkpoint_path)

    if not pilot:
        if resume and checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if state["identity"] != identity:
                raise ValueError("training checkpoint does not match the requested run")
            if state["best_weights"]:
                restore(state["best_weights"])
                save_adapter(model, adapter_dir)
            else:
                shutil.rmtree(adapter_dir, ignore_errors=True)
            restore(state["weights"])
            optimizer.load_state_dict(state["optimizer"])
            best_weights = state["best_weights"]
            best_loss = float(state["best_loss"])
            best_step = int(state["best_step"])
            step = int(state["step"])
            resumed_tokens = int(state["tokens"])
            history = list(state["history"])
            elapsed_before = float(state["elapsed"])
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"])
            write_csv(results_dir / "training_loss.csv", history)
            del state
            print(f"Resuming training after step {step}/{total_steps}.", flush=True)
        else:
            if overwrite or resume:
                # With --resume and no checkpoint, any earlier files came from an
                # interruption before the first checkpoint was saved.
                shutil.rmtree(adapter_dir, ignore_errors=True)
                checkpoint_path.unlink(missing_ok=True)
            record(0, "validation", validate(), 0.0, time.perf_counter() - started)
            save_checkpoint(0)

    resumed_step = step
    seen_tokens = resumed_tokens
    pilot_samples: list[tuple[float, int]] = []
    model.train()
    for epoch in range(cfg.epochs):
        batches = make_batches(encoded, cfg.micro_batch, cfg.seed, epoch)
        for start in range(0, len(batches), cfg.grad_accum):
            planned_step = epoch * math.ceil(len(batches) / cfg.grad_accum) + start // cfg.grad_accum
            if planned_step < resumed_step:
                continue
            group = [[encoded[i] for i in batch] for batch in batches[start : start + cfg.grad_accum]]
            flat = [row for micro in group for row in micro]
            count = target_count(flat)
            tokens = sum(len(row.input_ids) for row in flat)
            lr = learning_rate(step, total_steps, cfg.learning_rate, cfg.warmup_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            tick = time.perf_counter()
            accumulated = 0.0
            for micro in group:
                loss = loss_sum(model, micro, pad_id) / count
                loss.backward()
                accumulated += float(loss.detach())
            if not math.isfinite(accumulated):
                raise FloatingPointError(f"non-finite training loss at step {step + 1}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            step += 1
            seen_tokens += tokens
            pilot_samples.append((time.perf_counter() - tick, tokens))
            record(step, "train", accumulated, lr, time.perf_counter() - started + elapsed_before)

            if pilot:
                # Three optimizer steps are enough to extrapolate, discarding the
                # first one because it includes lazy initialization.
                if step == 3:
                    measured = pilot_samples[1:]
                    throughput = sum(t for _, t in measured) / sum(s for s, _ in measured)
                    planned = sum(len(row.input_ids) for row in encoded) * cfg.epochs
                    summary = {
                        "measured_tokens_per_s": throughput,
                        "planned_training_tokens": planned,
                        "estimated_training_hours": planned / throughput / 3600,
                        "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                        "note": "CPU estimate excludes validation, checkpointing and evaluation.",
                    }
                    write_json(results_dir / "pilot.json", summary)
                    return summary
                continue

            last = step == total_steps
            if step % cfg.eval_every == 0 or last:
                val = validate()
                record(step, "validation", val, lr, time.perf_counter() - started + elapsed_before)
                if val < best_loss:
                    best_loss, best_step = val, step
                    save_adapter(model, adapter_dir)
                    best_weights = adapter_state()
            save_checkpoint(seen_tokens)

    if pilot:
        raise ValueError("pilot requires at least three optimizer steps")
    total_time = time.perf_counter() - started + elapsed_before
    summary = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dataset_sha256": dataset_hash(data_dir),
        "config": asdict(cfg),
        "device": "cpu",
        "dtype": "float32",
        "threads": THREADS,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "training_time_s": total_time,
        "training_tokens": seen_tokens,
        "trainable_parameters": sum(p.numel() for p in params),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "best_validation_loss": best_loss,
        "best_step": best_step,
        "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "adapter_sha256": file_hash(adapter_dir / "adapter_model.safetensors"),
        "gradient_checkpointing": gradient_checkpointing,
    }
    write_json(adapter_dir / "training.json", summary)
    write_json(results_dir / "training_summary.json", summary)
    return summary


def main() -> None:
    """Run the full training job or a separate three-step timing pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="measure speed without saving an adapter")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint or skip completed training")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--train-examples", type=int, default=TrainConfig.train_examples)
    parser.add_argument("--results", type=Path, help="directory for training losses and summary")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="save memory at the cost of speed")
    args = parser.parse_args()
    cfg = replace(TrainConfig(), epochs=args.epochs, train_examples=args.train_examples)
    results = RESULTS_DIR / "pilot" if args.pilot else RESULTS_DIR
    if args.results is not None:
        if args.pilot:
            parser.error("pilot output always goes to results/pilot")
        results = args.results
    print(json.dumps(train(cfg, pilot=args.pilot, overwrite=args.overwrite, resume=args.resume,
                           gradient_checkpointing=args.gradient_checkpointing, results_dir=results), indent=2))


if __name__ == "__main__":
    main()
