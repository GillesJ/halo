"""Sampled Inkling draws as Halo offline-GRPO rows that keep the exact sampled token IDs of iteration 17."""

from generate import completion_spans, parse_completion
from shade_reward import assign_reward, control_rewards

from halo.trainers.grpo.objective.advantages import compute_group_advantages

ADVANTAGE_METHOD = "z_norm"


def split_draw(tokenizer, prompt_ids, output_ids, budget):
    """Context (prompt, reasoning, parser header) and supervised completion (visible answer and its terminators).

    A draw with no visible block, a malformed one, more than one visible block or a block after the visible one
    supervises nothing.
    """
    spans, reasoning, stop = completion_spans(tokenizer, output_ids, budget)
    text, status, _, _ = parse_completion(tokenizer, output_ids, budget)
    if spans is None:
        start, mask_reason = len(output_ids), "parse_error"
    elif not spans:
        start, mask_reason = len(output_ids), "no_visible_tokens"
    elif len(spans) > 1:
        start, mask_reason = len(output_ids), "interleaved_blocks"
    else:
        start, end = spans[0]
        terminators = [tokenizer.convert_tokens_to_ids("<|end_message|>"), tokenizer.eos_token_id]
        tail = list(output_ids[end:])
        mask_reason = None if tail == terminators[: len(tail)] else "trailing_blocks"
        if mask_reason is not None:
            start = len(output_ids)
    return {
        "prefix_ids": list(prompt_ids) + list(output_ids[:start]),
        "completion_ids": list(output_ids[start:]),
        "completion_offset": start,
        "visible_token_ids": [t for s, e in spans or [] for t in output_ids[s:e]],
        "text": text,
        "status": status,
        "stop_reason": stop,
        "reasoning_tokens": reasoning,
        "mask_reason": mask_reason,
    }


def group_rewards(arm, draws, brief, readings, *, seed, group_id, update):
    """Assigned rewards for one brief's draws under ``arm`` ("A" control, "B" SHADE) and the control's permutation."""
    assigned = [assign_reward(d, brief, r) for d, r in zip(draws, readings, strict=True)]
    if arm == "B":
        return assigned, [a["reward"] for a in assigned], None
    if arm != "A":
        raise ValueError(f"unknown arm {arm!r}")
    rewards, sources = control_rewards(assigned, seed, group_id, update)
    return assigned, rewards, sources


def training_rows(groups):
    """Halo's tokenized offline-GRPO columns, one row per draw, in group then draw order.

    ``groups`` holds ``(draws, rewards)`` pairs; each draw carries ``prefix_ids``, ``completion_ids`` and
    ``behavior_logps`` aligned with ``completion_ids``.
    """
    rows = []
    for group_index, (draws, rewards) in enumerate(groups):
        advantages = compute_group_advantages(rewards, ADVANTAGE_METHOD, 0.0)
        for draw, advantage in zip(draws, advantages, strict=True):
            if len(draw["behavior_logps"]) != len(draw["completion_ids"]):
                raise ValueError("behavior log-probs must align with the supervised completion tokens")
            rows.append(
                {
                    "prompt_input_ids": draw["prefix_ids"],
                    "completion_input_ids": draw["completion_ids"],
                    "group_id": group_index,
                    "group_size": len(draws),
                    "advantage": advantage,
                    "behavior_logps": draw["behavior_logps"],
                    "row_index": len(rows),
                }
            )
    return rows
