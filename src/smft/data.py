"""Deterministic synthetic support messages for a fictional bicycle-rental shop.

Labels are sampled before the text is rendered, so ground truth never depends on
another model. Splits use disjoint booking numbers, and the shifted test split
also uses unseen wording and unseen products.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from smft.config import DATA_DIR, SEED

FIELDS = ("booking", "dept", "priority", "refund")
DEPARTMENTS = ("PAY", "LOG", "FIX", "USER")
SPLITS = {
    "demos": 2,
    "train": 320,
    "validation": 32,
    "test": 24,
    "test_shifted": 24,
}
ID_RANGES = {
    "demos": (1000, 1099),
    "train": (1100, 5999),
    "validation": (6000, 6999),
    "test": (7000, 7999),
    "test_shifted": (8000, 8999),
}
PRODUCTS = ("road bike", "mountain bike", "city bike", "helmet", "child seat", "cargo bike")
SHIFTED_PRODUCTS = ("tandem", "folding bike", "electric scooter", "trailer", "pannier")

ISSUES = {
    "PAY": [
        "You charged me twice for the {p}.",
        "The invoice for my {p} has the wrong price.",
        "There is an extra fee on my card for the {p}.",
    ],
    "LOG": [
        "My {p} has not been delivered.",
        "The courier brought the {p} to the wrong address.",
        "I am still waiting for the {p} shipment.",
    ],
    "FIX": [
        "The {p} needs a repair.",
        "Part of my {p} is broken.",
        "My {p} is damaged and needs servicing.",
    ],
    "USER": [
        "I cannot log in to manage my {p}.",
        "My account password reset failed when I tried to view the {p}.",
        "My profile shows the wrong phone number for the {p} account.",
    ],
}
SHIFTED_ISSUES = {
    "PAY": [
        "My bank statement lists two payments for one {p}.",
        "Why was more money taken from my wallet than the {p} costs?",
    ],
    "LOG": [
        "The {p} never arrived at my home.",
        "Someone dropped the {p} off at a neighbor's house instead of mine.",
    ],
    "FIX": [
        "Can a mechanic look at the {p}? It has a cracked component.",
        "The {p} stopped working properly; it was working when I rented it.",
    ],
    "USER": [
        "I am locked out of my user profile and cannot see the {p}.",
        "Please update the email address registered to my account for the {p}.",
    ],
}

# Each urgency phrase is unambiguous under the published priority rules.
URGENCY = {
    1: [
        "The battery is giving off smoke.",
        "I saw sparks coming from the wiring.",
        "The brakes failed while I was riding.",
    ],
    2: [
        "I need this resolved today.",
        "Please fix this by tomorrow.",
    ],
    3: [
        "There is no rush.",
        "Next month would be fine.",
        "",
    ],
}
SHIFTED_URGENCY = {
    1: [
        "It overheated and started burning near my house.",
        "The steering snapped off, which is dangerous.",
    ],
    2: [
        "This has to be handled before the end of today.",
        "I am leaving tomorrow morning and need an answer before then.",
    ],
    3: [
        "Yesterday was busy, but I can wait a few weeks.",
        "Whenever your team has time next week is okay.",
    ],
}
REFUNDS = {
    True: ["Please refund my payment.", "I want my money back."],
    False: ["I do not want a refund.", "No refund is needed.", ""],
}
SHIFTED_REFUNDS = {
    True: ["Could you return the amount I paid?", "Please reimburse me."],
    False: ["Keep the payment; just solve the problem.", "Refunds are not what I am asking for.", ""],
}


@dataclass(frozen=True)
class Example:
    """One message and the exact record a correct system should produce."""

    id: str
    split: str
    text: str
    target: dict[str, Any]


def compact(value: Any) -> str:
    """Use one serialization so training targets stay short and consistent."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def make_example(rng: random.Random, split: str, index: int, used: set[int]) -> Example:
    """Render a sampled label into a message with optional distractors."""
    shifted = split == "test_shifted"
    issues = SHIFTED_ISSUES if shifted else ISSUES
    urgency = SHIFTED_URGENCY if shifted else URGENCY
    refunds = SHIFTED_REFUNDS if shifted else REFUNDS
    low, high = ID_RANGES[split]

    def number() -> int:
        # Unique numbers across the whole dataset prevent split leakage through IDs.
        available = [n for n in range(low, high + 1)]
        if len(used) >= len(available):
            raise ValueError(f"exhausted identifiers for {split}")
        while True:
            n = rng.choice(available)
            if n not in used:
                used.add(n)
                return n

    dept = DEPARTMENTS[index % len(DEPARTMENTS)]
    priority = rng.choice((1, 2, 2, 3, 3))
    refund = rng.random() < 0.4
    product = rng.choice(SHIFTED_PRODUCTS if shifted else PRODUCTS)
    booking: str | None = None
    clauses = [rng.choice(issues[dept]).format(p=product)]
    if rng.random() >= 0.2:
        n = number()
        booking = f"BK-{n}"
        formats = (
            (f"Regarding the current reservation, its number is {n}.", f"Active rental reference: {n}.")
            if shifted
            else (f"Current booking: {n}.", f"This is about booking #{n}.", f"Booking number {n}.")
        )
        clauses.append(rng.choice(formats))
    if rng.random() < 0.4:
        m = number()
        distractors = (
            (f"As a side note, reservation {m} from last year is closed.", f"Customer number: {m}.")
            if shifted
            else (f"My previous booking {m} is already closed.", f"My member ID is {m}.")
        )
        clauses.append(rng.choice(distractors))
    clauses.append(rng.choice(urgency[priority]))
    clauses.append(rng.choice(refunds[refund]))
    clauses = [c for c in clauses if c]
    # Shuffle clauses to discourage learning a fixed sentence order.
    rng.shuffle(clauses)
    return Example(
        id=f"{split}-{index:04d}",
        split=split,
        text=" ".join(clauses),
        target={"booking": booking, "dept": dept, "priority": priority, "refund": refund},
    )


def generate(seed: int = SEED) -> dict[str, list[Example]]:
    """Generate all splits with disjoint texts and identifiers."""
    result: dict[str, list[Example]] = {}
    seen: set[str] = set()
    used: set[int] = set()
    for offset, (split, count) in enumerate(SPLITS.items()):
        rng = random.Random(seed + offset)
        rows: list[Example] = []
        while len(rows) < count:
            ex = make_example(rng, split, len(rows), used)
            if ex.text not in seen:
                seen.add(ex.text)
                rows.append(ex)
        result[split] = rows
    # Fixed demonstrations cover both a missing booking and a multi-rule case,
    # keeping the two-shot prompt informative without increasing its length.
    result["demos"] = [
        Example(
            "demos-0000",
            "demos",
            "Current booking: 1001. You charged me twice for the road bike. Please refund my payment. There is no rush.",
            {"booking": "BK-1001", "dept": "PAY", "priority": 3, "refund": True},
        ),
        Example(
            "demos-0001",
            "demos",
            "My member ID is 1002. My city bike has not been delivered. The brakes failed while I was riding.",
            {"booking": None, "dept": "LOG", "priority": 1, "refund": False},
        ),
    ]
    return result


def write_dataset(directory: Path = DATA_DIR, seed: int = SEED) -> None:
    """Write JSONL splits and a checksum manifest used to detect stale results."""
    directory.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for split, rows in generate(seed).items():
        content = "".join(compact(asdict(row)) + "\n" for row in rows)
        (directory / f"{split}.jsonl").write_text(content, encoding="utf-8")
        hashes[split] = hashlib.sha256(content.encode()).hexdigest()
    manifest = {"seed": seed, "counts": SPLITS, "sha256": hashes}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def read_split(split: str, directory: Path = DATA_DIR) -> list[Example]:
    """Read a split and reject files that no longer match the manifest."""
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    content = (directory / f"{split}.jsonl").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(content).hexdigest() != manifest["sha256"][split]:
        raise ValueError(f"{split} does not match the dataset manifest")
    return [Example(**json.loads(line)) for line in content.decode().splitlines() if line]


def dataset_hash(directory: Path = DATA_DIR) -> str:
    """Identify the complete dataset with one digest."""
    return hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()


def main() -> None:
    """Regenerate the committed synthetic dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    write_dataset(args.out, args.seed)
    print(f"Wrote {sum(SPLITS.values())} examples to {args.out}")


if __name__ == "__main__":
    main()
