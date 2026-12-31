"""Build CSV tables, a Markdown table and PNG charts exclusively from saved measurements."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from smft.config import RESULTS_DIR
from smft.data import FIELDS
from smft.prompts import ARMS
from smft.scoring import f1, score, wilson
from smft.storage import write_csv


def percentile95(values: list[float]) -> float:
    """Use nearest-rank p95, which is well defined for small evaluation sets."""
    if not values:
        raise ValueError("cannot compute a percentile of no values")
    ordered = sorted(values)
    index = max(0, (95 * len(ordered) + 99) // 100 - 1)
    return ordered[index]


def aggregate(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, float]]:
    """Aggregate quality and latency; throughput is total tokens divided by total time."""
    if not rows:
        raise ValueError("cannot aggregate no predictions")
    scores = [score(str(row["text"]), row["target"]) for row in rows]
    n = len(rows)
    exact = sum(int(s["exact_match"]) for s in scores)
    low, high = wilson(exact, n)
    field_f1: dict[str, float] = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for field in FIELDS:
        counts = {key: sum(int(s["fields"][field][key]) for s in scores) for key in totals}
        field_f1[field] = f1(**counts)
        for key in totals:
            totals[key] += counts[key]
    # Extra keys are spurious predictions and should reduce the overall field score.
    totals["fp"] += sum(int(s["extra_fields"]) for s in scores)
    latencies = [float(row["latency_s"]) for row in rows]
    decode_s = sum(float(row["decode_s"]) for row in rows)
    summary = {
        "n": n,
        "exact_match": exact / n,
        "exact_match_ci95_low": low,
        "exact_match_ci95_high": high,
        "lenient_exact_match": sum(int(s["lenient_exact_match"]) for s in scores) / n,
        "json_valid": sum(int(s["json_valid"]) for s in scores) / n,
        "schema_valid": sum(int(s["schema_valid"]) for s in scores) / n,
        "field_f1_micro": f1(**totals),
        "latency_mean_s": statistics.mean(latencies),
        "latency_p50_s": statistics.median(latencies),
        "latency_p95_s": percentile95(latencies),
        "decode_tokens_per_s": sum(int(row["decode_tokens"]) for row in rows) / decode_s if decode_s else None,
        "output_tokens_per_s": sum(int(row["output_tokens"]) for row in rows) / sum(latencies) if sum(latencies) else None,
        "prompt_tokens_mean": statistics.mean(float(row["prompt_tokens"]) for row in rows),
        "output_tokens_mean": statistics.mean(float(row["output_tokens"]) for row in rows),
        "truncated_rate": sum(int(row["truncated"]) for row in rows) / n,
    }
    return summary, field_f1


def paired(results: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Compare LoRA with every other arm on identical examples."""
    if "lora" not in results:
        return []
    reference = {
        row["id"]: bool(score(row["text"], row["target"])["exact_match"]) for row in results["lora"]
    }
    output: list[dict[str, Any]] = []
    for name, rows in results.items():
        if name == "lora":
            continue
        other = {row["id"]: bool(score(row["text"], row["target"])["exact_match"]) for row in rows}
        if set(reference) != set(other):
            raise ValueError(f"lora and {name} were evaluated on different examples")
        wins = sum(reference[k] and not other[k] for k in reference)
        losses = sum(other[k] and not reference[k] for k in reference)
        output.append({
            "comparison": f"lora vs {name}",
            "n": len(reference),
            "lora_only_correct": wins,
            "other_only_correct": losses,
            "both_correct": sum(reference[k] and other[k] for k in reference),
            "both_wrong": sum(not reference[k] and not other[k] for k in reference),
        })
    return output


def build_report(out: Path = RESULTS_DIR) -> str:
    """Generate reports from complete arms only, avoiding partial-result comparisons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []
    fingerprints: list[dict[str, Any]] = []
    for name in ARMS:
        meta_path = out / "runs" / f"{name}.meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("complete"):
            print(f"Skipping incomplete arm: {name}")
            continue
        path = out / "runs" / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        results[name] = rows
        fingerprints.append(meta["fingerprint"])
        for split in ("all", "test", "test_shifted"):
            selected = rows if split == "all" else [r for r in rows if r["split"] == split]
            if not selected:
                continue
            metrics, fields = aggregate(selected)
            summary_rows.append({
                "arm": name,
                "split": split,
                **metrics,
                "disk_mb": meta["disk_mb"],
                "adapter_mb": meta["adapter_mb"],
                "peak_ram_mb": meta["peak_ram_mb"],
                "runtime": meta["runtime"],
                "precision": meta["precision"],
            })
            field_rows.append({"arm": name, "split": split, **fields})
    if not summary_rows:
        raise ValueError(f"no completed evaluation runs in {out}")
    if len({fp["dataset_sha256"] for fp in fingerprints}) != 1:
        raise ValueError("completed arms use different datasets")
    if len({frozenset(r["id"] for r in rows) for rows in results.values()}) != 1:
        raise ValueError("completed arms use different evaluation examples")
    adapters = {fp["adapter_sha256"] for fp in fingerprints if fp.get("adapter_sha256")}
    if len(adapters) > 1:
        raise ValueError("completed arms use different adapters")

    write_csv(out / "summary.csv", summary_rows)
    write_csv(out / "per_field_f1.csv", field_rows)
    comparisons = paired(results)
    if comparisons:
        write_csv(out / "paired_comparison.csv", comparisons)

    def fmt(value: Any, digits: int = 1, percent: bool = False) -> str:
        if value is None:
            return "n/a"
        return f"{float(value) * 100:.1f}%" if percent else f"{float(value):.{digits}f}"

    lines = [
        "| Arm | Test exact match | Shifted exact match | JSON valid | Field F1 | Median latency (s) | Decode tok/s | Disk (MB) | Peak RAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lookup = {(r["arm"], r["split"]): r for r in summary_rows}
    for name in results:
        overall = lookup[(name, "all")]
        cells = [
            name,
            fmt(lookup.get((name, "test"), {}).get("exact_match"), percent=True),
            fmt(lookup.get((name, "test_shifted"), {}).get("exact_match"), percent=True),
            fmt(overall["json_valid"], percent=True),
            fmt(overall["field_f1_micro"], 3),
            fmt(overall["latency_p50_s"], 2),
            fmt(overall["decode_tokens_per_s"], 2),
            fmt(overall["disk_mb"], 0),
            fmt(overall["peak_ram_mb"], 0),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    (out / "report.md").write_text(
        "# Results\n\nAll measurements were collected on CPU.\n\n" + table, encoding="utf-8"
    )

    from matplotlib.ticker import PercentFormatter

    labels = {
        "base_zero": "0.5B zero-shot",
        "base_few": "0.5B two-shot",
        "lora": "0.5B LoRA",
        "qwen7b_zero": "7B zero-shot",
        "qwen7b_few": "7B two-shot",
        "lora_full": "0.5B LoRA, full prompt",
        "lora_merged": "0.5B LoRA, merged",
    }
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.38
    for offset, (split, label, color) in enumerate((
        ("test", "Familiar wording", "#4169d8"),
        ("test_shifted", "Unseen wording", "#e8835c"),
    )):
        values = [lookup.get((name, split), {}).get("exact_match", 0.0) for name in names]
        positions = [i + (offset - 0.5) * width for i in range(len(names))]
        bars = ax.bar(positions, values, width, label=label, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{v * 100:.1f}%" for v in values], padding=3, fontsize=8)
    ax.set_xticks(range(len(names)), [labels.get(name, name) for name in names])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Strict exact-match accuracy")
    ax.set_title("Exact match on familiar and unseen wording")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name in names:
        row = lookup[(name, "all")]
        ax.scatter(row["latency_p50_s"], row["exact_match"], s=65,
                   color="#119c80" if name == "lora" else "#4169d8", zorder=3)
        left = name == "qwen7b_zero"
        ax.annotate(labels.get(name, name), (row["latency_p50_s"], row["exact_match"]),
                    xytext=(-8 if left else 8, 7), textcoords="offset points",
                    ha="right" if left else "left")
    ax.set_xlabel("Median latency per request, CPU (s)")
    ax.set_ylabel("Strict exact-match accuracy, both splits")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(left=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(alpha=0.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.2)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)

    loss_path = out / "training_loss.csv"
    if loss_path.exists():
        with loss_path.open(encoding="utf-8", newline="") as handle:
            history = list(csv.DictReader(handle))
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for kind, label, color in (
            ("train", "Training", "#4169d8"),
            ("validation", "Validation", "#e8835c"),
        ):
            points = [r for r in history if r["kind"] == kind]
            ax.plot([int(r["step"]) for r in points], [float(r["loss"]) for r in points],
                    label=label, color=color, marker="o" if kind == "validation" else None)
            if kind == "validation" and len(points) > 1:
                for point in points[1:]:
                    ax.annotate(f"{float(point['loss']):.3f}",
                                (int(point["step"]), float(point["loss"])),
                                xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Answer-token cross-entropy")
        ax.set_title("LoRA training and validation loss")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "training_loss.png", dpi=150)
        plt.close(fig)
    return table


def main() -> None:
    """Generate and print the report for an existing results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(build_report(args.out), end="")


if __name__ == "__main__":
    main()
