"""The frozen protocol of the online run in force (plan 18's, or the file ``SHADE_PROTOCOL`` names) and the order in
which its training briefs reach the trainer."""

import json
import os
from pathlib import Path

PROTOCOL_PATH = Path(__file__).with_name(os.environ.get("SHADE_PROTOCOL", "shade-online-protocol.json"))
PROTOCOL = json.loads(PROTOCOL_PATH.read_bytes())
SEED = PROTOCOL["seed"]
GRPO = PROTOCOL["grpo"]
ITERATION = f"iteration-{PROTOCOL['iteration']}"
# Plan 18's frozen file predates the arms table; its arms are the shuffled control and the GPTTrace reward.
ARMS = tuple(PROTOCOL.get("arms", {"A": "shuffled", "B": "gpttrace"}))
# The arm the probe trains and the gate reads: plan 18's GPTTrace arm, else the one the arms table lists first.
MAIN_ARM = next(iter(PROTOCOL["arms"])) if "arms" in PROTOCOL else "B"
# Attention adapters fold into the packed release vLLM serves (plans 18 and 19a); expert adapters do not fold into
# packed experts, and the pinned vLLM refuses bf16 ones, so plan 19's writers answer in-process.
VLLM_VALIDATION = PROTOCOL["validation"]["engine"].lower().startswith("vllm")
# Plan 19a gathers one brief's draws into each optimizer step; earlier plans take TRL's row shuffle.
WHOLE_GROUPS = PROTOCOL.get("whole_groups_per_step", False)
BRIEFS_PER_GENERATION = GRPO["generation_batch_size"] // GRPO["num_generations"]
STEPS_PER_GENERATION = GRPO["generation_batch_size"] // (
    GRPO["per_device_train_batch_size"] * GRPO["gradient_accumulation_steps"]
)


def generation_order(rows, briefs=BRIEFS_PER_GENERATION):
    """The pool's briefs regrouped, in arrival order, into runs of ``briefs`` that share one prompt length, so every
    generation batch needs no padding; a length's leftover briefs are dropped."""
    waiting, order = {}, []
    for row in rows:
        group = waiting.setdefault(row["prompt_tokens"], [])
        group.append(row)
        if len(group) == briefs:
            order += group
            del waiting[row["prompt_tokens"]]
    return order
