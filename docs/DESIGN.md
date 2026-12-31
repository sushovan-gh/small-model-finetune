# Design

This document records the original experiment plan, including its initial runtime estimates. Measured results are in the [README](../README.md) and [results/](../results/).

## Question

When does a LoRA-fine-tuned 0.5B model outperform prompting a 7B model on a narrow task, and how much latency and storage does each approach require?

## Task

Convert a synthetic customer message for a fictional bicycle-rental shop into a fixed JSON record:

```json
{"booking":"BK-1888","dept":"PAY","priority":1,"refund":true}
```

| Field | Rule |
|---|---|
| `booking` | `BK-` plus the current four-digit booking number, or null. Ignore member IDs and previous bookings. |
| `dept` | `PAY` payment, `LOG` delivery, `FIX` repair, `USER` account. |
| `priority` | 1 for a safety hazard; otherwise 2 if action is needed today or tomorrow; otherwise 3. |
| `refund` | True only when the customer requests money back. Includes explicit refusals of refunds as negatives. |

Structured extraction was chosen over simple classification because it tests several decisions at once, and over text-to-SQL because JSON objects have one unambiguous equality check. Outputs are short, which keeps CPU evaluation manageable. The departmental codes and business rules represent the kind of internal convention that fine-tuning can teach a small model.

All prompted baselines receive the complete rules. The fine-tuned model learns them from examples and uses a shorter prompt, reflecting how a specialist model would be deployed. The results therefore compare practical configurations, not identical prompts.

## Architecture

```mermaid
flowchart LR
    G[Seeded synthetic generator] --> D[Train, validation, test, shifted test]
    D --> T[LoRA training: Qwen2.5-0.5B]
    T --> A[Best adapter by validation loss]
    D --> E[Evaluation]
    A --> E
    O[Ollama Qwen2.5 7B] --> E
    E --> R[Raw predictions]
    R --> P[CSV, Markdown and PNG reports]
    A --> M[Optional merged model]
```

## Data and leakage controls

The generator uses seed 42 and samples labels before rendering shuffled sentences.

| Split | Examples | Purpose |
|---|---:|---|
| `demos` | 2 | Identical demonstrations for both two-shot arms |
| `train` | 320 | LoRA training |
| `validation` | 32 | Loss monitoring and checkpoint selection |
| `test` | 24 | New messages using wording seen during training |
| `test_shifted` | 24 | Unseen wording, products and disjoint identifiers |

Booking numbers are unique across splits. Checksums in `data/manifest.json` bind saved runs to the dataset. Test sets must not be used to choose hyperparameters.

## Training

- Model: `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), pinned to revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- LoRA rank 8, alpha 16, dropout 0.05, on `q_proj`, `k_proj`, `v_proj` and `o_proj`: about 1.08 million trainable parameters (0.22%).
- 320 examples, 2 epochs, microbatch 2, gradient accumulation 4 (effective batch 8), 80 optimizer steps.
- AdamW, learning rate 3e-4, 5% linear warmup, linear decay, gradient clipping at 1.0.
- CPU float32, 7 threads. A separate pilot measures actual speed before committing to the full run.
- Maximum sequence length 256. Longer examples fail rather than silently losing their labels.
- Loss covers only the answer and its end-of-turn token. The output layer is evaluated only at those positions to avoid large vocabulary projections for prompt tokens.
- Validate before training, every 20 optimizer steps and at the end. Save the adapter with the lowest validation loss.

A custom training loop avoids Trainer and the `datasets` library. JSONL files are sufficient for this small dataset.

## Comparison matrix

| Arm | Model and runtime | Prompt | Default |
|---|---|---|---|
| `base_zero` | Qwen2.5-0.5B, transformers float32 | Full rules | Yes |
| `base_few` | Qwen2.5-0.5B, transformers float32 | Full rules + 2 demonstrations | Yes |
| `lora` | Qwen2.5-0.5B + LoRA, transformers float32 | Short task instruction | Yes |
| `qwen7b_zero` | Qwen2.5 7B, Ollama | Full rules | Yes |
| `qwen7b_few` | Qwen2.5 7B, Ollama | Full rules + 2 demonstrations | Yes |
| `lora_full` | Qwen2.5-0.5B + LoRA, transformers float32 | Full rules | Optional ablation; this prompt differs from training |
| `lora_merged` | Merged Qwen2.5-0.5B, transformers | Short task instruction | Optional |

All arms use greedy decoding, a limit of 96 new tokens and no constrained JSON decoding. Each default arm evaluates the same 48 examples. One warmup request per arm is excluded. Evaluation checkpoints every response and rejects resumption if the data, prompt or weights changed.

## Metrics

- **Exact match:** the entire response is a JSON object with exactly the expected keys and typed values. Key order and whitespace do not matter.
- **Lenient exact match:** extracts an embedded JSON object, separating formatting errors from incorrect content.
- **JSON validity and schema validity:** reported separately.
- **Field F1:** correct field values are true positives; incorrect emitted values are false positives and false negatives; missing values are false negatives. Null must be emitted explicitly when required.
- **Latency and tokens/s:** wall-clock latency, plus decode throughput and end-to-end output throughput.
- **Disk and RAM:** disk includes all required model files. RAM is sampled resident memory, including the Ollama server and runner for the 7B model. Each arm runs in a separate process.
- **Training:** elapsed time, peak training memory, trainable parameters, and training and validation loss curves.
- **Uncertainty:** Wilson 95% intervals and paired wins and losses against LoRA.

## Measured pilot

A three-step CPU pilot measured **181.7 training tokens/s**, using **3,316 MB** peak process RAM. Training sequences average 76.6 tokens, so the 49,006 training tokens take approximately **5 minutes**, or about 7–10 minutes including validation and checkpoints. One base-model inference took 1.81 seconds and one pilot LoRA inference took 2.30 seconds, both on CPU. The pilot LoRA adapter had only three updates and had not yet learned the task. The initial planning estimates below were substantially higher.

## Estimated CPU runtime

Hardware: 8-core Xeon, 15 GB RAM, no GPU. These are planning estimates, not benchmark results.

Qwen2.5-0.5B has 494M parameters, about 358M of them in its transformer blocks. A forward pass costs roughly 0.72 GFLOP per token. LoRA still backpropagates into earlier activations; assuming about 2.5 times the forward cost gives roughly 1.8 GFLOP per training token. A short local NumPy float32 matrix multiplication reached about 98 GFLOP/s. Assuming 20–80 GFLOP/s effective throughput for the full transformer gives roughly 11–45 training tokens per second.

The short prompt, message and answer are estimated at about 140 tokens. Thus 320 × 2 × 140 = 89,600 training tokens, or approximately **35 minutes to 2 hours 15 minutes**, with about **one hour** as the central estimate. Validation and padding add some overhead.

| Stage | Estimate |
|---|---|
| Training pilot | A few minutes |
| Full training | 1–2 hours, typically around 1–1.5 hours |
| Three 0.5B evaluation arms, 144 requests | 10–30 minutes at 4–12 seconds per request |
| Two 7B evaluation arms, 96 requests | 40–75 minutes at 25–45 seconds per request |

The 7B estimate is informed by previous local CPU benchmarks, where structured extraction often took roughly 20–80 seconds depending on prompt length and machine load. The complete experiment is expected to take about **2.5–4 hours**.

Expected training memory is roughly 4–8 GB: 2 GB for float32 weights plus activations and temporary buffers. If memory is insufficient, use `--gradient-checkpointing`, which increases compute time. The 1.5B model would take roughly three times as long and is deferred unless the pilot is much faster than expected.

If the pilot predicts more than 3 hours of training, reduce the run to one epoch before starting the full experiment.

## Export

`smft.merge` writes a standalone bfloat16 merged model without additional downloads. Evaluation reloads it as float32 for consistency with the other small-model arms; its disk size remains that of the saved bfloat16 files. GGUF conversion is deferred because the llama.cpp converter is not installed locally.

## Limitations

- The dataset is synthetic and template-based. High accuracy would not establish performance on real customer messages.
- Transformers float32 and Ollama quantized inference are different runtimes. Latency comparisons include that difference, and Ollama may reuse cached prompt prefixes.
- Memory sampling can miss brief peaks. Ollama measurements include its server overhead and the runner serving the benchmark model, excluding runners for other models.
- Summed resident memory can double-count shared pages.
- Only 48 test examples and one training seed are planned, so small differences should not be treated as conclusive.
- Evaluation can resume after interruption, and completed arms are skipped. Training saves adapter, optimizer and random-generator state after every optimizer step and resumes from the latest checkpoint.

## Dependencies and CI

Python 3.13 is supported by CPU-only PyTorch 2.16.0. `requirements.txt` contains lightweight dependencies used by CI. `requirements-train.txt` pins the complete training environment. CI tests use synthetic data, a character tokenizer, fake backends and mocked HTTP, and never downloads models.
