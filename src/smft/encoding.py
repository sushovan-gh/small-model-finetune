"""Tokenization and completion-only loss masks, independent of torch for CI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from smft.data import Example, compact
from smft.prompts import ARMS, build_messages

IGNORE = -100


@dataclass(frozen=True)
class Encoded:
    """Token IDs and labels for one supervised example."""

    input_ids: list[int]
    labels: list[int]


def render(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render text first, avoiding differences in chat-template return types."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(text, str):
        raise TypeError("chat template did not return text")
    return text


def encode(tokenizer: Any, example: Example, max_length: int) -> Encoded:
    """Mask the prompt so training only teaches the answer and how to stop."""
    prompt = render(tokenizer, build_messages(example, ARMS["lora"], []))
    prompt_ids: list[int] = list(tokenizer.encode(prompt, add_special_tokens=False))
    # Qwen ends assistant turns with <|im_end|>. Learning this token prevents
    # the model from continuing after the JSON object.
    answer = compact(example.target) + "<|im_end|>"
    answer_ids: list[int] = list(tokenizer.encode(answer, add_special_tokens=False))
    if len(prompt_ids) + len(answer_ids) > max_length:
        # Truncating would silently remove labels or the end-of-turn token.
        raise ValueError(
            f"{example.id}: {len(prompt_ids) + len(answer_ids)} tokens exceeds max_length={max_length}"
        )
    return Encoded(prompt_ids + answer_ids, [IGNORE] * len(prompt_ids) + answer_ids)


def collate(rows: list[Encoded], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad only to the longest row in the batch to avoid wasted CPU work."""
    if not rows:
        raise ValueError("empty batch")
    width = max(len(row.input_ids) for row in rows)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in rows:
        pad = width - len(row.input_ids)
        batch["input_ids"].append(row.input_ids + [pad_id] * pad)
        batch["attention_mask"].append([1] * len(row.input_ids) + [0] * pad)
        batch["labels"].append(row.labels + [IGNORE] * pad)
    return batch


def make_batches(
    encoded: list[Encoded], micro_batch: int, seed: int, epoch: int
) -> list[list[int]]:
    """Shuffle reproducibly, then group similar lengths within small pools.

    Local length sorting reduces padding while retaining variation between epochs.
    """
    import random

    if micro_batch < 1:
        raise ValueError("micro_batch must be positive")
    rng = random.Random(seed + epoch)
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
    batches: list[list[int]] = []
    pool = micro_batch * 16
    for start in range(0, len(indices), pool):
        chunk = sorted(indices[start : start + pool], key=lambda i: len(encoded[i].input_ids))
        batches.extend(chunk[i : i + micro_batch] for i in range(0, len(chunk), micro_batch))
    rng.shuffle(batches)
    return batches
