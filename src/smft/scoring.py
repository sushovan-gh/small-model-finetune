"""Deterministic scoring; every arm is judged by the same parsing rules."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from smft.data import DEPARTMENTS, FIELDS


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys because silently keeping one value hides ambiguity."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    """Python accepts NaN and Infinity, which are not valid JSON."""
    raise ValueError(f"invalid JSON constant: {value}")


def parse(text: str) -> tuple[bool, Any]:
    """Parse the entire response, ignoring only surrounding whitespace."""
    try:
        return True, json.loads(text.strip(), object_pairs_hook=_unique, parse_constant=_reject_constant)
    except (ValueError, TypeError):
        return False, None


def lenient_parse(text: str) -> dict[str, Any] | None:
    """Find an embedded object to separate content errors from formatting errors."""
    ok, value = parse(text)
    if ok:
        return value if isinstance(value, dict) else None
    decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_reject_constant)
    for match in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def same(a: Any, b: Any) -> bool:
    """Avoid Python's equality between booleans, integers and equal floats."""
    return type(a) is type(b) and a == b


def matches(pred: dict[str, Any] | None, gold: dict[str, Any]) -> bool:
    """Require exactly the expected keys and typed values."""
    return (
        pred is not None
        and set(pred) == set(gold)
        and all(same(pred[k], gold[k]) for k in gold)
    )


def schema_valid(pred: Any) -> bool:
    """Check conformance to the output schema independently of correctness."""
    if not isinstance(pred, dict) or set(pred) != set(FIELDS):
        return False
    booking = pred["booking"]
    return (
        (booking is None or (isinstance(booking, str) and re.fullmatch(r"BK-[0-9]{4}", booking) is not None))
        and isinstance(pred["dept"], str)
        and pred["dept"] in DEPARTMENTS
        and type(pred["priority"]) is int
        and pred["priority"] in (1, 2, 3)
        and type(pred["refund"]) is bool
    )


def score(text: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Score one output. Null is a meaningful value: the field must still be emitted."""
    valid, value = parse(text)
    pred = value if valid and isinstance(value, dict) else None
    fields: dict[str, dict[str, int]] = {}
    for field in FIELDS:
        present = pred is not None and field in pred
        correct = present and pred is not None and same(pred[field], gold[field])
        fields[field] = {
            "tp": int(correct),
            "fp": int(present and not correct),
            "fn": int(not correct),
        }
    return {
        "json_valid": valid,
        "schema_valid": schema_valid(value) if valid else False,
        "exact_match": matches(pred, gold),
        "lenient_exact_match": matches(lenient_parse(text), gold),
        "extra_fields": len(set(pred) - set(FIELDS)) if pred is not None else 0,
        "fields": fields,
    }


def f1(tp: int, fp: int, fn: int) -> float:
    """Compute F1, defining an empty or completely failed count as zero."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def wilson(successes: int, n: int) -> tuple[float, float]:
    """Give a 95% interval because the CPU evaluation sets are necessarily small."""
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)
