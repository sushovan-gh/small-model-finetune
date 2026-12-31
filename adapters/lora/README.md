# Evaluated LoRA adapter

This is the exact 4.35 MB adapter evaluated in this repository, at training step 80.
The weights are unchanged. Only the adapter configuration was rewritten to identify
the base model and its pinned revision instead of a local directory.

- Base model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), revision 7ae557604adf67be50417f59c2c2f167def9a775.
- Training data: 320 synthetic customer messages for a fictional bicycle-rental shop.
- System prompt: "Convert the customer message into the rental support JSON."
- License: Apache-2.0, following the base model. See [LICENSE](LICENSE).

Evaluation and merging use this adapter automatically when no locally trained
adapter exists in artifacts/adapter/. A locally trained adapter takes precedence.
The adapter performs poorly on wording that differs from its training templates;
see the [main README](../../README.md).
