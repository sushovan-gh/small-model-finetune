"""Merge trained LoRA weights into a standalone transformers model, entirely offline."""

from __future__ import annotations

import argparse
import shutil


def main() -> None:
    """Save a bfloat16 merged model for inference without the PEFT adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from smft.config import BASE_DIR, MERGED_DIR, THREADS, inference_adapter_dir

    if MERGED_DIR.exists():
        if not args.overwrite:
            parser.error(f"{MERGED_DIR} exists; pass --overwrite to replace it")
        shutil.rmtree(MERGED_DIR)
    torch.set_num_threads(THREADS)
    base = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.float32, local_files_only=True)
    # Merge in float32 before converting, preserving more of the small adapter update.
    adapter_dir = inference_adapter_dir()
    merged = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True).merge_and_unload()
    merged = merged.to(dtype=torch.bfloat16)
    merged.config.use_cache = True
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_DIR, local_files_only=True).save_pretrained(MERGED_DIR)
    shutil.copy2(adapter_dir / "training.json", MERGED_DIR / "training.json")
    print(f"Saved merged model to {MERGED_DIR}")


if __name__ == "__main__":
    main()
