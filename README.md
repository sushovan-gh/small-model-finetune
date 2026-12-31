# Small-Model Fine-Tuning

[![CI](https://github.com/sushovan-gh/small-model-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/small-model-finetune/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20LoRA-EE4C2C?logo=pytorch&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white) ![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

![Small-model fine-tuning: LoRA on Qwen2.5 0.5B reached 87.5% exact match on familiar wording but only 8.3% on unseen wording, where Qwen2.5 7B with two examples reached 37.5%.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

Can a LoRA-fine-tuned **Qwen2.5 0.5B** model replace a prompted **Qwen2.5 7B** model on a narrow structured-extraction task? This benchmark fine-tunes the small model entirely on a CPU and compares five configurations. Everything runs locally, without API keys or cloud inference.

**Main result:** LoRA was the most accurate configuration on messages written like its training data (**87.5%** exact match), with a median CPU latency of **1.11 seconds** across both test sets. On unseen wording, it fell to **8.3%**, while the 7B model with two examples reached **37.5%**. The fine-tuned model learned the training templates much better than it learned to generalize beyond them.

## Architecture

```mermaid
flowchart TD
    G[Seeded synthetic generator] --> D[Train and validation data]
    G --> E[Regular and shifted test data]
    D --> T[CPU LoRA training<br/>Qwen2.5 0.5B]
    T -->|Lowest validation loss| A[4.35 MB LoRA adapter]
    B[Qwen2.5 0.5B base<br/>Transformers float32] --> S[Base zero-shot and two-shot]
    B --> L[LoRA inference<br/>short prompt]
    A --> L
    O[Qwen2.5 7B<br/>Ollama Q4_K_M] --> Q[7B zero-shot and two-shot]
    E --> S
    E --> L
    E --> Q
    S --> R[Raw predictions]
    L --> R
    Q --> R
    R --> P[Deterministic scoring<br/>CSV tables and PNG charts]
```

## Task and Methodology

Each model converts a customer message for a fictional bicycle-rental shop into a JSON record:

```json
{"booking":"BK-1888","dept":"PAY","priority":1,"refund":true}
```

| Field | Rule |
|---|---|
| `booking` | `BK-` plus the current four-digit booking number, or `null` if absent. Member IDs, customer numbers and previous bookings are distractors. |
| `dept` | `PAY` payment, `LOG` delivery, `FIX` repair, `USER` account. |
| `priority` | 1 for any safety hazard; otherwise 2 if action is needed today or tomorrow; otherwise 3. |
| `refund` | `true` only when the customer requests money back. |

**All data is synthetic**, generated deterministically with seed 42. Labels are sampled before the messages are rendered. Booking numbers and other numeric identifiers are unique across splits.

| Split | Examples | Purpose |
|---|---:|---|
| `train` | 320 | Fine-tuning |
| `validation` | 32 | Monitoring loss and selecting the adapter |
| `demos` | 2 | The same demonstrations for both two-shot baselines |
| `test` | **24** | New messages using wording seen during training |
| `test_shifted` | **24** | Unseen wording and products |

**There are only 24 examples in each test split**, so one example changes a split's accuracy by 4.2 percentage points.

| Arm | Model and runtime | Prompt |
|---|---|---|
| `base_zero` | Qwen2.5 0.5B, Transformers float32 | Full rules |
| `base_few` | Qwen2.5 0.5B, Transformers float32 | Full rules + 2 demonstrations |
| `lora` | Qwen2.5 0.5B + LoRA, Transformers float32 | Short instruction only |
| `qwen7b_zero` | Qwen2.5 7B, Ollama Q4_K_M | Full rules |
| `qwen7b_few` | Qwen2.5 7B, Ollama Q4_K_M | Full rules + 2 demonstrations |

**The comparison uses different runtimes and prompts.** All 0.5B arms ran as **float32 in Transformers**, whereas the 7B arms ran as a **Q4_K_M quantized model in Ollama**. LoRA received only the shorter prompt `Convert the customer message into the rental support JSON.`, because it learned the rules from training examples. Averaged over both test sets, LoRA processed 62.9 prompt tokens, compared with 154.9 for zero-shot and 267.9 for two-shot prompting. The exact prompts are in [src/smft/prompts.py](src/smft/prompts.py).

All arms used greedy decoding with seed 42, seven threads and a maximum of 96 new tokens. No arm used constrained JSON decoding. Latency excludes model loading and one warmup request per arm.

### Metrics

- **Strict exact match:** the entire response must be a JSON object with exactly the expected keys and typed values. Whitespace and key order do not matter.
- **Lenient exact match:** extracts an embedded JSON object first, including one inside a Markdown code fence. This separates formatting errors from incorrect content.
- **JSON valid:** the entire response parses as JSON. **Schema valid**, also recorded in the CSV, additionally checks the required keys, types and allowed values.
- **Field F1:** micro-F1 over the four fields of strictly parsed responses. An incorrect value counts as both a false positive and a false negative. A missing value, including an omitted `null`, counts as a false negative.

Both strict and lenient metrics were defined before the full benchmark. No LLM judge is used.

## Results (CPU Only)

**All timings below are CPU measurements** from an 8-core Intel Xeon machine with 15 GB RAM and no GPU. Each arm answered the same 48 messages.

| Arm | Regular exact match | Shifted exact match | Overall exact match | JSON valid | Field F1 |
|---|---:|---:|---:|---:|---:|
| 0.5B zero-shot | 0.0% (0/24) | 0.0% (0/24) | 0.0% (0/48) | 0.0% | 0.000 |
| 0.5B two-shot | 8.3% (2/24) | 0.0% (0/24) | 4.2% (2/48) | 100.0% | 0.542 |
| **0.5B LoRA** | **87.5% (21/24)** | 8.3% (2/24) | 47.9% (23/48) | **100.0%** | 0.734 |
| 7B zero-shot | 37.5% (9/24) | 4.2% (1/24) | 20.8% (10/48) | 52.1% | 0.568 |
| 7B two-shot | 79.2% (19/24) | **37.5% (9/24)** | **58.3% (28/48)** | 97.9% | **0.879** |

![Strict exact-match accuracy for all five arms on regular and shifted tests](results/accuracy.png)

Across both splits, LoRA was correct on 6 messages where the 7B two-shot model was wrong, and the 7B two-shot model was correct on 11 where LoRA was wrong. They were both correct on 17 and both wrong on 14. On the regular split alone, LoRA's lead is two messages. The 95% Wilson intervals overlap substantially: 69.0–95.7% for LoRA and 59.5–91.3% for 7B two-shot.

### Performance and resources

All latency and throughput values are CPU-only and cover both test sets.

| Arm | Median latency (s) | Mean latency (s) | p95 latency (s) | Decode tokens/s | Disk (MB) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B zero-shot | 2.13 | 2.36 | 3.31 | 18.54 | 1,000 | 2,487 |
| 0.5B two-shot | 1.57 | 3.86 | 6.95 | 6.58 | 1,000 | 2,487 |
| 0.5B LoRA | **1.11** | **1.10** | **1.26** | 20.44 | 1,004 | 2,483 |
| 7B zero-shot | 6.34 | 9.45 | 14.50 | 4.12 | 4,683 | 5,204 |
| 7B two-shot | 3.97 | 6.21 | 8.21 | 3.92 | 4,683 | 5,036 |

![Overall exact-match accuracy against median CPU latency](results/accuracy_vs_latency.png)

LoRA's median latency was about 3.6 times lower than that of 7B two-shot. The LoRA disk size includes the base model; the adapter itself is **4.35 MB**. Memory is sampled resident memory; the 7B measurement includes the Ollama server and its runner.

The nearest-rank p95 over 48 requests does not include every extreme outlier. Several individual requests were much slower, as described [below](#timing-anomalies).

Raw predictions are in [results/runs/](results/runs/). Aggregated data is in [summary.csv](results/summary.csv), [per_field_f1.csv](results/per_field_f1.csv) and [paired_comparison.csv](results/paired_comparison.csv).

## Training

The base model is `Qwen/Qwen2.5-0.5B-Instruct`, pinned to revision `7ae557604adf67be50417f59c2c2f167def9a775`.

- LoRA rank 8, alpha 16 and dropout 0.05 on `q_proj`, `k_proj`, `v_proj` and `o_proj`.
- 1,081,344 trainable parameters, about 0.22% of the model's 495 million parameters.
- Two epochs over 320 examples, effective batch size 8, for 80 optimizer steps.
- AdamW with learning rate 3e-4, 5% linear warmup and linear decay; seed 42.
- CPU float32 with seven threads. Loss covers only the answer tokens and the end-of-turn token.

| Optimizer step | Validation loss |
|---:|---:|
| 0 | 3.386 |
| 20 | 0.200 |
| 40 | 0.071 |
| 60 | 0.018 |
| **80** | **0.014** |

![Training and validation loss over 80 optimizer steps](results/training_loss.png)

**Training took 416.0 seconds (6 minutes 56 seconds) on CPU**, including validation and checkpointing, with a peak process memory of 3,292 MB. It processed 49,006 tokens. The lowest validation loss was at step 80, and that adapter was selected. The validation set uses the same wording as training, so its low loss did not reveal the later failure on unseen wording. The complete benchmark, including evaluation of all five arms, took 32 minutes 42 seconds.

### Timing anomalies

Between training steps 15 and 16, elapsed time jumped from **65.7 s to 146.4 s**. That interval lasted **80.7 s**, whereas the median interval between training steps was **3.5 s**. Validation and adapter selection happen every 20 steps, so neither explains this jump. The log contains no resumed-training message. The system kernel log recorded a **virtual machine fork** during that interval, consistent with the virtual machine having been suspended and restored. The exact cause and duration of any pause cannot be separated from the computation itself. Loss remained stable across the interval (0.3036 to 0.3091).

The reported training time retains this interval. Replacing that one interval with a median training step would give an estimated **339 seconds (5 minutes 39 seconds)**; this estimate is not used in the reported results.

Four evaluation requests were also unusually slow:

| Arm | Example | Recorded CPU latency (s) |
|---|---|---:|
| 0.5B two-shot | `test-0020` | 95.8 |
| 7B zero-shot | `test-0020` | 102.6 |
| 7B zero-shot | `test_shifted-0019` | 41.8 |
| 7B two-shot | `test-0023` | 95.8 |

The outputs and token counts of these requests do not explain such long durations. Together with the training spike, they are consistent with interruptions or contention on the shared virtual machine, but the saved measurements do not establish a separate cause for each request. All original timings are retained. Median latency is therefore more representative than mean latency or aggregate decoding throughput; for example, the spike lowers the reported decoding throughput of 0.5B two-shot.

## Failure Analysis

### Markdown fences and generation limits

The review covered all **240 saved predictions**, and every reported metric matched the raw outputs. **None of the 240 outputs was truncated.** The longest response was 41 tokens, well below the 96-token limit.

| Arm | Bare JSON | Entirely wrapped in Markdown | Malformed JSON | Strict exact match | Lenient exact match |
|---|---:|---:|---:|---:|---:|
| 0.5B zero-shot | 0/48 | 48/48 | 0/48 | 0.0% (0/48) | 6.3% (3/48) |
| 0.5B two-shot | 48/48 | 0/48 | 0/48 | 4.2% (2/48) | 4.2% (2/48) |
| 0.5B LoRA | 48/48 | 0/48 | 0/48 | 47.9% (23/48) | 47.9% (23/48) |
| 7B zero-shot | 25/48 | 23/48 | 0/48 | 20.8% (10/48) | 37.5% (18/48) |
| 7B two-shot | 47/48 | 0/48 | 1/48 | 58.3% (28/48) | 58.3% (28/48) |

The prompt asked for JSON only. The predefined strict metric therefore rejects Markdown fences, while the predefined lenient metric gives those responses credit when their content is correct. This is an intentional distinction, not a scoring bug. Removing fences would raise 7B zero-shot exact match from 9/24 to 11/24 on the regular set and from 1/24 to 7/24 on the shifted set. Even with lenient scoring, 7B two-shot remains the most accurate arm overall. The original scores are unchanged.

The one malformed response came from 7B two-shot on `test_shifted-0011`. It ended after 23 tokens and contained an extra quotation mark in `"priority":2","refund":false`.

### Why LoRA dropped on unseen wording

**LoRA returned `null` for the booking in every one of the 24 shifted messages.** It got the booking right only for the three messages that actually had no booking. Those three include both of its exact matches; in four other messages, the booking was its only error.

Training used only three booking phrases: `Current booking: ...`, `This is about booking #...` and `Booking number ...`. The shifted set instead used `Regarding the current reservation, its number is ...` and `Active rental reference: ...`. The outputs are consistent with LoRA relying on those memorized phrases, although the experiment does not isolate the effect of each change. LoRA was also given no rules at inference time.

Ignoring four-digit identifiers, all 83 sentences in the regular test set appear in the training data, while none of the 98 sentences in the shifted test set does. The shifted set also changes products, department descriptions, urgency phrases and refund wording.

The table below counts correct values per field. For these diagnostic counts only, JSON is extracted from Markdown fences so that formatting does not hide content errors; the malformed response counts as incorrect.

| Arm | Split | Booking | Department | Priority | Refund |
|---|---|---:|---:|---:|---:|
| 0.5B zero-shot | Regular | 24/24 | 6/24 | 5/24 | 22/24 |
| 0.5B zero-shot | Shifted | 11/24 | 5/24 | 11/24 | 14/24 |
| 0.5B two-shot | Regular | 17/24 | 10/24 | 8/24 | 24/24 |
| 0.5B two-shot | Shifted | 14/24 | 6/24 | 10/24 | 15/24 |
| 0.5B LoRA | Regular | 24/24 | 24/24 | 21/24 | 24/24 |
| 0.5B LoRA | Shifted | **3/24** | 20/24 | **8/24** | 17/24 |
| 7B zero-shot | Regular | 24/24 | 19/24 | 16/24 | 24/24 |
| 7B zero-shot | Shifted | 20/24 | 20/24 | 13/24 | 21/24 |
| 7B two-shot | Regular | 24/24 | 23/24 | 22/24 | 22/24 |
| 7B two-shot | Shifted | 16/24 | 17/24 | 20/24 | 23/24 |

LoRA's department classification transferred relatively well (20/24 on the shifted set). Priority transferred poorly: 14 of its 16 shifted priority errors assigned the highest priority. The shifted task was harder for the best model on each split; even 7B two-shot missed 7 of the 8 shifted booking numbers introduced by `Active rental reference: ...`.

### Examples from every arm

| Arm | Example | What went wrong |
|---|---|---|
| 0.5B zero-shot | `test-0004`: an incorrect helmet invoice, with "There is no rush." | Returned priority 1 instead of 3 inside a Markdown fence. |
| 0.5B two-shot | `test-0001`: a missing city bike shipment and a request for money back | Returned `{"booking":"BK-","dept":"REFUND","priority":3,"refund":true}`. Valid JSON, but both `BK-` and `REFUND` violate the schema. |
| 0.5B LoRA | `test-0009`: sparks from wiring and a cargo bike that had not arrived | Returned priority 3 instead of 1. All three of its regular-set failures were priority errors. |
| 0.5B LoRA | `test_shifted-0000`: a duplicate payment, a refund request and an overheating product | Returned no booking, priority 3 and no refund; the expected values were `BK-8155`, priority 1 and a refund. |
| 7B zero-shot | `test_shifted-0001`: a misdelivered trailer with no booking number | Invented booking `BK-0001` and chose repair instead of delivery. |
| 7B two-shot | `test-0003`: a profile showing the wrong phone number, without a deadline | Returned priority 2 instead of 3, treating an unspecified deadline as urgent. |

## Trade-offs and Limitations

I would use the fine-tuned 0.5B model for a stable, well-known message format where low latency and low memory use matter, after validating it on representative messages. Training took only about seven minutes on CPU. For customer messages with varied wording, I would use the 7B model with examples, or train and evaluate the small model on much more diverse paraphrases.

- **Specialization versus generalization:** all 48 LoRA outputs followed the schema, including every incorrect one. Schema validation alone would not detect its content errors.
- **Changing rules:** LoRA needs no demonstrations and fewer prompt tokens, but changing the business rules requires collecting labels and retraining. Prompted baselines can receive updated rules immediately.
- **Unequal runtimes and prompts:** the speed and memory comparison combines model size, float32 versus Q4_K_M, Transformers versus Ollama, and different prompt lengths. Ollama may also reuse cached prompt prefixes. These results do not isolate the effect of fine-tuning on speed.
- **Small synthetic evaluation:** there are only 24 regular and 24 shifted examples, and one training seed. Results on templated messages do not establish performance on real customer messages.
- **Shared CPU:** timings include intermittent stalls. Each configuration ran once.
- **Memory measurement:** periodic sampling can miss brief peaks, and summed resident memory can double-count shared pages.
- **Unmeasured options:** the optional `lora_full` and `lora_merged` arms were not run, so this benchmark does not show whether the full prompt would improve LoRA on shifted messages.

Possible next experiments, not performed here, are to train on more diverse phrasings, evaluate LoRA with the full rules, and compare both models under the same quantized runtime.

## How to Run Locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and, for the 7B baselines, Ollama. The combined benchmark script also uses Linux `flock` and `curl`. Run commands from the repository root.

```bash
git clone https://github.com/sushovan-gh/small-model-finetune.git
cd small-model-finetune

uv venv --python 3.13
uv pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements-train.txt
export PYTHONPATH=src

# Download the pinned base model: about 1.0 GB
.venv/bin/python -m smft.download --confirm

ollama pull qwen2.5:7b-instruct    # about 4.7 GB
```

If Ollama is not already running, start it in another terminal with `ollama serve`.

### Use the included adapter

[adapters/lora/](adapters/lora/) contains the exact adapter used for these results. Download only the 0.5B base model to run these examples; Ollama and retraining are not needed.

```bash
.venv/bin/python -m smft.evaluate --arms lora --limit 1 --out results/pilot
```

Evaluation and merging automatically use the included adapter unless a locally trained adapter exists in `artifacts/adapter/`.

To extract a record from a single message:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from smft.backends import HFBackend
from smft.prompts import SHORT

backend = HFBackend("adapter")
message = "Current booking: 7022. You charged me twice for the city bike. Please refund my payment."
result = backend.generate([
    {"role": "system", "content": SHORT},
    {"role": "user", "content": message},
])
print(result.text)
PY
```

### Regenerate the published report offline

This needs only the lightweight dependencies in `requirements.txt` and does not load a model.

```bash
mkdir -p results/fresh/replay
cp -r results/runs results/training_loss.csv results/fresh/replay/
PYTHONPATH=src .venv/bin/python -m smft.report --out results/fresh/replay
```

### Re-evaluate with the included adapter

```bash
.venv/bin/python -m smft.evaluate --out results/fresh/evaluation
cp results/training_loss.csv results/training_summary.json results/fresh/evaluation/
.venv/bin/python -m smft.report --out results/fresh/evaluation
```

### Train and run the complete benchmark

```bash
# Optional: measure training speed with three optimizer steps
.venv/bin/python -m smft.train --pilot

# Train from scratch, evaluate all five arms, and generate the report
bash scripts/run_benchmark.sh results/fresh/full
```

The combined script defaults to `results/fresh` and writes the new run separately from the published results. Rerunning the same command resumes training and evaluation. It takes an exclusive lock at `$TMPDIR/small-model-finetune.lock` (`/tmp/small-model-finetune.lock` when `TMPDIR` is unset); set `BENCH_LOCK_FILE` to use another lock file when coordinating with other benchmarks.

Training and evaluation can also be run separately:

```bash
.venv/bin/python -m smft.train --resume --results results/fresh/manual
.venv/bin/python -m smft.evaluate --out results/fresh/manual
.venv/bin/python -m smft.report --out results/fresh/manual
```

Use `--gradient-checkpointing` with `smft.train` to reduce training memory at the cost of speed, and `--overwrite` with a new results directory to train again from scratch. Retraining on different hardware may produce different weights.

To export an optional merged model and evaluate the additional arms:

```bash
.venv/bin/python -m smft.merge
.venv/bin/python -m smft.evaluate --arms lora_full lora_merged --out results/fresh/optional
.venv/bin/python -m smft.report --out results/fresh/optional
```

### Tests

```bash
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/ruff check .
.venv/bin/pytest -q
```

All tests run offline. In the lightweight environment, the training resume test is skipped because it needs PyTorch, Transformers and PEFT; in the full training environment it runs using a tiny randomly initialized model. CI uses the lightweight environment. The training environment also generates the README image with `.venv/bin/python scripts/make_hero.py`.

## Project Layout

```text
data/                    synthetic splits, demonstrations and checksums
adapters/lora/           evaluated LoRA adapter and its metadata
src/smft/                data generation, training, inference, scoring and reporting
scripts/                 combined benchmark launcher and hero image renderer
tests/                   offline tests
results/                 raw predictions, CSV metrics, training history and charts
results/fresh/           new runs; ignored by Git
docs/                    experiment design and README image
```

See [docs/DESIGN.md](docs/DESIGN.md) for the original experiment design.

## License

Code and synthetic data are released under the [MIT License](LICENSE). The included adapter is distributed under the base model's [Apache-2.0 license](adapters/lora/LICENSE).
