# Results

All measurements were collected on CPU.

| Arm | Test exact match | Shifted exact match | JSON valid | Field F1 | Median latency (s) | Decode tok/s | Disk (MB) | Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_zero | 0.0% | 0.0% | 0.0% | 0.000 | 2.13 | 18.54 | 1000 | 2487 |
| base_few | 8.3% | 0.0% | 100.0% | 0.542 | 1.57 | 6.58 | 1000 | 2487 |
| lora | 87.5% | 8.3% | 100.0% | 0.734 | 1.11 | 20.44 | 1004 | 2483 |
| qwen7b_zero | 37.5% | 4.2% | 52.1% | 0.568 | 6.34 | 4.12 | 4683 | 5204 |
| qwen7b_few | 79.2% | 37.5% | 97.9% | 0.879 | 3.97 | 3.92 | 4683 | 5036 |
