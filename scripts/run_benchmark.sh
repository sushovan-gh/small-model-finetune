#!/usr/bin/env bash
# Run or resume the full benchmark while holding a benchmark lock.
# Usage: bash scripts/run_benchmark.sh [output-directory]
# Override BENCH_LOCK_FILE to coordinate with other benchmarks on the same machine.
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRANSFORMERS_VERBOSITY=error

PY="$PWD/.venv/bin/python"
if [ "$#" -gt 1 ]; then
    echo "Usage: bash scripts/run_benchmark.sh [output-directory]" >&2
    exit 2
fi
export SMFT_RUN_OUT="${1:-results/fresh}"
LOCK="${BENCH_LOCK_FILE:-${TMPDIR:-/tmp}/small-model-finetune.lock}"
echo "Waiting for benchmark lock $LOCK"
exec 9>>"$LOCK"
flock 9

echo "Starting small-model-finetune benchmark at $(date '+%Y-%m-%d %H:%M:%S %Z')"

"$PY" -m smft.train --resume --results "$SMFT_RUN_OUT"

"$PY" -m smft.evaluate --arms base_zero base_few lora --out "$SMFT_RUN_OUT"

for arm in qwen7b_zero qwen7b_few; do
    ready=0
    for attempt in $(seq 1 31); do
        if curl --noproxy '*' -fsS --max-time 5 http://localhost:11434/api/tags >/dev/null 2>&1; then
            ready=1
            break
        fi
        echo "Ollama is not available before $arm (attempt $attempt/31)."
        if [ "$attempt" -lt 31 ]; then
            sleep 10
        fi
    done
    if [ "$ready" -ne 1 ]; then
        # A previously completed arm needs no server when resuming.
        if ! "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$SMFT_RUN_OUT/runs/$arm.meta.json" 2>/dev/null; then
            echo "Ollama did not become available for $arm." >&2
            exit 1
        fi
    fi
    "$PY" -m smft.evaluate --arms "$arm" --out "$SMFT_RUN_OUT"
done

"$PY" -m smft.report --out "$SMFT_RUN_OUT"

"$PY" - <<'PY'
import json
import os
from pathlib import Path

from smft.prompts import ARMS

out = Path(os.environ["SMFT_RUN_OUT"])

for name, arm in ARMS.items():
    if not arm.optional:
        meta = json.loads((out / "runs" / f"{name}.meta.json").read_text())
        if not meta.get("complete"):
            raise SystemExit(f"{name} is incomplete")
for filename in ("summary.csv", "accuracy.png", "accuracy_vs_latency.png", "training_loss.csv", "training_loss.png"):
    path = out / filename
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing report output: {path}")
PY

echo "Finished at $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "ALL FINETUNE RUNS COMPLETE"
