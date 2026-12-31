"""Prompt construction shared by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from smft.data import Example, compact

# Every prompted baseline receives the complete labeling rules, so the fine-tuned
# model is not compared against a baseline that has to guess hidden conventions.
SPEC = (
    "Extract compact JSON with keys booking, dept, priority, refund.\n"
    "booking: BK- followed by the current 4-digit booking number, or null if absent. "
    "Ignore member IDs, customer numbers and previous bookings.\n"
    "dept: PAY=payment, LOG=delivery, FIX=repair, USER=account.\n"
    "priority: 1 for any safety hazard; otherwise 2 if action is needed today or tomorrow; otherwise 3.\n"
    "refund: true only if the customer requests money back; otherwise false.\n"
    "Output only JSON."
)
# A fine-tuned specialist stores the conventions in its weights, which allows a
# shorter production prompt. Both lengths are reported for transparency.
SHORT = "Convert the customer message into the rental support JSON."


@dataclass(frozen=True)
class Arm:
    """Define one comparison arm."""

    backend: str
    weights: str
    few_shot: bool = False
    full_prompt: bool = True
    optional: bool = False


ARMS: dict[str, Arm] = {
    "base_zero": Arm("hf", "base"),
    "base_few": Arm("hf", "base", few_shot=True),
    "lora": Arm("hf", "adapter", full_prompt=False),
    "qwen7b_zero": Arm("ollama", "7b"),
    "qwen7b_few": Arm("ollama", "7b", few_shot=True),
    "lora_full": Arm("hf", "adapter", full_prompt=True, optional=True),
    "lora_merged": Arm("hf", "merged", full_prompt=False, optional=True),
}


def build_messages(example: Example, arm: Arm, demos: list[Example]) -> list[dict[str, str]]:
    """Build a chat; demonstrations use separate held-out identifiers and never test rows."""
    messages = [{"role": "system", "content": SPEC if arm.full_prompt else SHORT}]
    if arm.few_shot:
        if not demos:
            raise ValueError("few-shot prompting requires demonstrations")
        for demo in demos:
            if demo.split != "demos":
                raise ValueError("demonstrations must come from the demos split")
            messages.append({"role": "user", "content": demo.text})
            messages.append({"role": "assistant", "content": compact(demo.target)})
    messages.append({"role": "user", "content": example.text})
    return messages
