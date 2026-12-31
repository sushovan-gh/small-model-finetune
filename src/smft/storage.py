"""Atomic result files so an interrupted run does not leave half-written reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _temporary(path: Path, suffix: str) -> Path:
    """Create the parent directory and return a neighboring temporary path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + suffix)


def write_json(path: Path, value: Any) -> None:
    """Write JSON through a temporary file and an atomic rename."""
    temp = _temporary(path, ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write homogeneous rows; refuse empty output rather than inventing columns."""
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    temp = _temporary(path, ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def directory_bytes(paths: list[Path]) -> int:
    """Count deployment files once, excluding hidden download metadata."""
    seen: set[Path] = set()
    total = 0
    for path in paths:
        candidates = path.rglob("*") if path.is_dir() else [path]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            if path.is_dir() and any(p.startswith(".") for p in candidate.relative_to(path).parts):
                continue
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                total += candidate.stat().st_size
    return total
