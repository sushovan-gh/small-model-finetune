"""Verify reproducibility, split isolation and prompt boundaries."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from smft.config import DATA_DIR
from smft.data import (
    PRODUCTS,
    SHIFTED_ISSUES,
    SHIFTED_PRODUCTS,
    SPLITS,
    generate,
    read_split,
    write_dataset,
)
from smft.encoding import IGNORE, collate, encode, make_batches
from smft.prompts import ARMS, SHORT, SPEC, build_messages
from smft.scoring import schema_valid


class FakeTokenizer:
    """Character tokenizer with deterministic special-token handling."""

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        """Mimic the text-rendering interface used by the real tokenizer."""
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode characters as code points so tests need no model download."""
        end = "<|im_end|>"
        if text.endswith(end):
            return [ord(c) for c in text[: -len(end)]] + [2]
        return [ord(c) for c in text]


def test_dataset_is_deterministic_and_committed() -> None:
    """Committed data must match the generator exactly."""
    generated = generate()
    assert generated == generate()
    for split, count in SPLITS.items():
        assert len(generated[split]) == count
        assert read_split(split, DATA_DIR) == generated[split]


def test_splits_do_not_leak() -> None:
    """Neither messages nor identifiers may occur in more than one split."""
    texts: set[str] = set()
    ids: dict[str, str] = {}
    for split, rows in generate().items():
        for row in rows:
            assert row.text not in texts
            texts.add(row.text)
            assert schema_valid(row.target)
            numbers = re.findall(r"\b[0-9]{4}\b", row.text)
            for number in numbers:
                assert number not in ids or ids[number] == split
                ids[number] = split
            booking = row.target["booking"]
            if booking is not None:
                assert booking.removeprefix("BK-") in numbers


def test_shifted_split_changes_wording() -> None:
    """The shifted set must exercise unseen problems and products."""
    products = "(?:" + "|".join(map(re.escape, SHIFTED_PRODUCTS)) + ")"
    for row in generate()["test_shifted"]:
        patterns = [
            re.escape(template).replace(re.escape("{p}"), products)
            for template in SHIFTED_ISSUES[row.target["dept"]]
        ]
        assert any(re.search(pattern, row.text) for pattern in patterns), row.text
        assert any(product in row.text for product in SHIFTED_PRODUCTS)
        assert not any(product in row.text for product in PRODUCTS)


def test_modified_dataset_is_rejected(tmp_path: Path) -> None:
    """A changed data file must not silently reuse previous results."""
    write_dataset(tmp_path)
    with (tmp_path / "test.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("changed")
    with pytest.raises(ValueError, match="manifest"):
        read_split("test", tmp_path)


def test_prompts_use_only_demonstrations() -> None:
    """Prompts contain the current input, and only few-shot arms get examples."""
    data = generate()
    ex = data["test"][0]
    demos = data["demos"]
    zero = build_messages(ex, ARMS["base_zero"], demos)
    few = build_messages(ex, ARMS["qwen7b_few"], demos)
    lora = build_messages(ex, ARMS["lora"], demos)
    assert zero[0]["content"] == SPEC
    assert len(zero) == 2
    assert len(few) == 2 + 2 * len(demos)
    assert lora[0]["content"] == SHORT
    with pytest.raises(ValueError):
        build_messages(ex, ARMS["base_few"], [data["train"][0]])


def test_encoding_masks_prompt_and_padding() -> None:
    """Only answer tokens, including end-of-turn, contribute to the loss."""
    data = generate()
    tokenizer = FakeTokenizer()
    rows = [encode(tokenizer, ex, 2000) for ex in data["train"][:3]]
    for row in rows:
        supervised = [label for label in row.labels if label != IGNORE]
        assert supervised[0] == ord("{")
        assert supervised[-2:] == [ord("}"), 2]
        start = len(row.labels) - len(supervised)
        assert all(label == IGNORE for label in row.labels[:start])
    batch = collate(rows, pad_id=0)
    for row, mask, labels in zip(rows, batch["attention_mask"], batch["labels"], strict=True):
        assert sum(mask) == len(row.input_ids)
        assert all(label == IGNORE for label in labels[len(row.input_ids):])
    with pytest.raises(ValueError, match="max_length"):
        encode(tokenizer, data["train"][0], 5)


def test_batches_cover_each_example_once() -> None:
    """Batching must neither drop nor duplicate training examples."""
    tokenizer = FakeTokenizer()
    rows = [encode(tokenizer, ex, 2000) for ex in generate()["train"][:11]]
    batches = make_batches(rows, 2, 42, 0)
    assert sorted(i for batch in batches for i in batch) == list(range(11))
    assert batches == make_batches(rows, 2, 42, 0)
