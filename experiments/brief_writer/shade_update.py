"""One iteration-17 arm update on the trainer GPU: GPTTrace rewards, sampled-token rows and a resumed Halo step."""

import gc
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from generate import render_prompt
from journal import Journal
from loguru import logger
from records import file_sha256, json_digest, tree_digest, write_json, write_jsonl
from safetensors.torch import load_file
from shade_detector import load_gpttrace
from shade_reward import MIN_WORDS
from shade_schedule import (
    ARMS,
    BRIEFS_PER_UPDATE,
    DRAWS,
    SEED,
    UPDATES,
    arm_root,
    load_batch,
    previous_receipt,
    receipt_path,
    update_briefs,
    verified_split,
)
from shade_scoring import IDENTITY, cached_readings
from shade_trajectories import group_rewards, split_draw, training_rows
from transformers import PreTrainedTokenizerFast

import halo
from halo.trainers.grpo.objective.advantages import STD_EPS

DIAGNOSTIC_EVERY = 4
SCRIPT = Path(__file__).with_name("shade_grpo.py")
RECIPE = Path("/opt/inkling/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml")
PARENT = Path("/mnt/results/training-v1/full/dpo-pedrotti")
DETECTOR = Path("/mnt/results/iteration-17/assets/gpttrace")


def score(draws, briefs, root, device):
    """GPTTrace readings of the draws a detector reward needs, keyed by the draw's index."""
    short = {b["group_id"]: b["short_request"] for b in briefs}
    needed = [
        i
        for i, d in enumerate(draws)
        if d["status"] == "ok" and not short[d["group_id"]] and d["visible_words"] >= MIN_WORDS
    ]
    if not needed:
        return {}, {"scored": 0, "fresh": 0, "seconds": 0.0}
    started = time.monotonic()
    components = load_gpttrace(DETECTOR, device)
    readings, fresh = cached_readings(
        [draws[i]["text"] for i in needed], components, device, Journal(root / "gpttrace-journal")
    )
    del components
    gc.collect()
    torch.cuda.empty_cache()
    return dict(zip(needed, readings, strict=True)), {
        "scored": len(needed),
        "fresh": fresh,
        "seconds": time.monotonic() - started,
    }


def trajectories(tokenizer, arm, update, batch, briefs, readings):
    """Per-draw reward records and the Halo rows, grouped by brief in frozen order."""
    draws = [r for r in batch["records"] if r["kind"] == "draw"]
    records, groups = [], []
    for brief in briefs:
        members = sorted(
            (i for i, d in enumerate(draws) if d["group_id"] == brief["group_id"]), key=lambda i: draws[i]["draw"]
        )
        if [draws[i]["draw"] for i in members] != list(range(DRAWS)):
            raise ValueError(f"{brief['id']}: expected {DRAWS} draws in the batch")
        assigned, rewards, sources = group_rewards(
            "B" if arm == "S" else arm,
            [draws[i] for i in members],
            brief,
            [readings.get(i) for i in members],
            seed=SEED,
            group_id=brief["group_id"],
            update=update,
        )
        split = []
        for slot, i in enumerate(members):
            d = draws[i]
            if d["update"] != update:
                raise ValueError("a draw belongs to another update")
            parts = split_draw(tokenizer, d["prompt_token_ids"], d["output_token_ids"], 2048)
            if parts["text"] != d["text"] or parts["status"] != d["status"]:
                raise ValueError("the visible-token split disagrees with the rollout parser")
            behavior = d["behavior_logps"][parts["completion_offset"] :]
            split.append({**parts, "behavior_logps": behavior})
            reading = readings.get(i)
            records.append(
                {
                    "arm": arm,
                    "update": update,
                    "id": d["id"],
                    "group_id": d["group_id"],
                    "draw": d["draw"],
                    "seed": d["seed"],
                    "status": d["status"],
                    "stop_reason": d["stop_reason"],
                    "visible_words": d["visible_words"],
                    "text_sha256": d["text_sha256"],
                    "output_tokens": len(d["output_token_ids"]),
                    "reasoning_tokens": d["reasoning_tokens"],
                    "output_ids_sha256": json_digest(d["output_token_ids"]),
                    "completion_offset": parts["completion_offset"],
                    "supervised_tokens": len(parts["completion_ids"]),
                    "mask_reason": parts["mask_reason"],
                    "behavior_logp_sum": sum(behavior),
                    "kind": assigned[slot]["kind"],
                    "reason": assigned[slot]["reason"],
                    "gpttrace": None if reading is None else reading["score"],
                    "windows": None if reading is None else [[w["start"], w["end"]] for w in reading["windows"]],
                    "own_reward": assigned[slot]["reward"],
                    "reward": rewards[slot],
                    "control_sources": sources,
                }
            )
        groups.append((split, rewards))
    rows = training_rows(groups)
    for record, row in zip(records, rows, strict=True):
        record["advantage"] = row["advantage"]
        record["row_index"] = row["row_index"]
    return records, rows


def summarize(records):
    """The update's monitoring scalars over its draws."""
    rewards = [r["reward"] for r in records]
    groups = {}
    for r in records:
        groups.setdefault(r["group_id"], []).append(r["reward"])
    scores = [r["gpttrace"] for r in records if r["gpttrace"] is not None]
    mean = sum(rewards) / len(rewards)
    return {
        "reward_mean": mean,
        "reward_std": math.sqrt(sum((x - mean) ** 2 for x in rewards) / len(rewards)),
        "tied_groups": sum(len(set(v)) == 1 for v in groups.values()),
        "zero_advantage_rows": sum(r["advantage"] == 0 for r in records),
        "advantage_abs_mean": sum(abs(r["advantage"]) for r in records) / len(records),
        "groups_below_std_eps": sum(len(set(v)) > 1 and statistics.stdev(v) < STD_EPS for v in groups.values()),
        "kinds": dict(Counter(r["kind"] for r in records)),
        "reasons": dict(Counter(r["reason"] for r in records)),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "masked_rows": sum(r["supervised_tokens"] == 0 for r in records),
        "gpttrace_mean": sum(scores) / len(scores) if scores else None,
        "visible_words_mean": sum(r["visible_words"] for r in records) / len(records),
        "output_tokens_mean": sum(r["output_tokens"] for r in records) / len(records),
    }


def diagnostics(tokenizer, root):
    """Teacher-forced validation pairs and the parent's fixed update-1 draws."""
    header = tokenizer.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>"])
    close = tokenizer.convert_tokens_to_ids(["<|end_message|>"]) + [tokenizer.eos_token_id]
    validation = [
        {
            "id": row["id"],
            "prefix_ids": render_prompt(tokenizer, row, return_dict=False) + header,
            **{
                f"{side}_ids": tokenizer.encode(row[side], add_special_tokens=False) + close
                for side in ("chosen", "rejected")
            },
        }
        for row in verified_split(root, "validation")
    ]
    parent = json.loads((root / "rollouts/parent-u01/batch.json").read_text())
    fixed = []
    for d in parent["records"]:
        if d["kind"] == "draw":
            parts = split_draw(tokenizer, d["prompt_token_ids"], d["output_token_ids"], 2048)
            if parts["completion_ids"]:
                fixed.append(
                    {
                        "id": f"{d['id']}#{d['draw']}",
                        "prefix_ids": parts["prefix_ids"],
                        "completion_ids": parts["completion_ids"],
                    }
                )
    return {"validation": validation, "fixed": fixed}


def configuration(arm_dir, request, step, resume):
    stock = yaml.safe_load(RECIPE.read_text())
    config = {k: stock[k] for k in ("pad_token", "moe_balancing", "use_peft", "lora_dropout", "lora_target_modules")}
    config.update(
        model_name_or_path=str(PARENT / "merged"),
        dataset=str(request),
        output_dir=str(arm_dir / "checkpoints"),
        seed=SEED,
        data_seed=SEED,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=BRIEFS_PER_UPDATE * DRAWS,
        max_steps=step,
        learning_rate=5e-6,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        kl_beta=0.0,
        loss_type="dapo",
        policy_gradient_formulation="reinforce",
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        min_log_prob=None,
        drop_degenerate_groups=False,
        max_prompt_length=None,
        max_completion_length=2048,
        remove_unused_columns=False,
        logging_steps=1,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        disable_tqdm=True,
        save_strategy="steps",
        save_steps=1,
        save_only_model=False,
        eval_strategy="no",
        push_to_hub=False,
        report_to="none",
        dataset_num_proc=1,
        generate_eval_examples=False,
        log_decoded_samples=False,
    )
    if resume is not None:
        config["resume_from_checkpoint"] = str(resume)
    return config


def adapter_delta(current, previous):
    """L2 norm of the change in every adapter tensor; ``previous`` ``None`` compares against PEFT's zero-B start."""
    now = load_file(current / "adapter_model.safetensors")
    before = load_file(previous / "adapter_model.safetensors") if previous is not None else None
    squared, changed = 0.0, 0
    for key, value in now.items():
        if before is None:
            diff = value.float() if "lora_B" in key else torch.zeros(())
        else:
            diff = value.float() - before[key].float()
        squared += float(diff.pow(2).sum())
        changed += int(bool(diff.abs().max() > 0))
    return {"l2": math.sqrt(squared), "tensors_changed": changed, "tensors": len(now)}


def sources():
    """Digests of the Halo package and experiment code this process runs."""
    return {
        "halo": tree_digest(Path(halo.__file__).parent),
        "halo_path": str(Path(halo.__file__).parent),
        "experiment": tree_digest(Path(__file__).parent),
        "experiment_path": str(Path(__file__).parent),
    }


def run_update(root, arm, update, device, commit):
    """Train arm ``arm`` on update ``update``'s batch once; a repeated call returns the stored receipt."""
    if arm not in ARMS or not 1 <= update <= UPDATES:
        raise ValueError("unknown arm or update")
    done = receipt_path(root, arm, update)
    if done.is_file():
        return json.loads(done.read_text())
    started = time.monotonic()
    previous = previous_receipt(root, arm, update)
    batch, batch_sha = load_batch(root, arm, update)
    if previous is None or previous["checkpoint"] is None:
        served = json.loads((PARENT / "trained.json").read_text())["adapter_sha256"]
    else:
        served = file_sha256(Path(previous["checkpoint"]) / "adapter_model.safetensors")
    if batch["settings"]["snapshot"]["adapter_model.safetensors"] != served:
        raise ValueError(f"arm {arm} update {update} was sampled from another adapter than the policy it trains")
    briefs = update_briefs(root, arm, update)
    draws = [r for r in batch["records"] if r["kind"] == "draw"]
    readings, scoring = score(draws, briefs, root, device)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(PARENT / "merged", local_files_only=True)
    records, rows = trajectories(tokenizer, arm, update, batch, briefs, readings)
    folder = done.parent
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "rewards.jsonl", records)
    prior_step = 0 if previous is None else previous["trainer_step"]
    prior_checkpoint = None if previous is None else previous["checkpoint"]
    receipt = {
        "arm": arm,
        "update": update,
        "batch_sha256": batch_sha,
        "snapshot": batch["settings"]["snapshot"],
        "rewards_sha256": file_sha256(folder / "rewards.jsonl"),
        "scoring": {**scoring, "identity": json_digest(IDENTITY)},
        "supervised_tokens": sum(len(r["completion_input_ids"]) for r in rows),
        "summary": summarize(records),
        "source": sources(),
    }
    if receipt["supervised_tokens"] == 0:
        logger.warning("Arm {} update {} has no supervised token; recorded as a no-op", arm, update)
        receipt.update(effective=False, trainer_step=prior_step, checkpoint=prior_checkpoint)
    else:
        step = prior_step + 1
        request = {"rows": rows}
        if update % DIAGNOSTIC_EVERY == 0:
            request["diagnostics"] = diagnostics(tokenizer, root)
        write_json(folder / "request.json", request)
        out = arm_root(root, arm) / "checkpoints"
        checkpoint = out / f"checkpoint-{step}"
        if (checkpoint / "trainer_state.json").is_file() and not (out / f"received-{step}.json").is_file():
            logger.warning("Checkpoint {} lacks its row receipt; discarding the unacknowledged step", checkpoint)
            shutil.rmtree(checkpoint)
        if not (checkpoint / "trainer_state.json").is_file():
            config = configuration(arm_root(root, arm), folder / "request.json", step, prior_checkpoint)
            (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
            commit()
            trained = time.monotonic()
            with (folder / "train.log").open("a") as log:
                subprocess.run(
                    [sys.executable, str(SCRIPT), str(folder / "config.yaml")],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=SCRIPT.parent,
                )
            receipt["train_seconds"] = time.monotonic() - trained
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        received = json.loads((out / f"received-{step}.json").read_text())
        if received.get("halo_path") != receipt["source"]["halo_path"]:
            raise ValueError("the trainer imported another Halo than the scoring process")
        if state["global_step"] != step or sorted(r["row_index"] for r in received["rows"]) != list(range(len(rows))):
            raise ValueError("the checkpoint does not hold exactly one step over this update's rows")
        for got in received["rows"]:
            row = rows[got["row_index"]]
            if got["prompt_sha256"] != json_digest(row["prompt_input_ids"]) or got["supervised_tokens"] != len(
                row["completion_input_ids"]
            ):
                raise ValueError("the trainer received other tokens than the update's rows")
        logs = [entry for entry in state["log_history"] if entry.get("step") == step and "loss" in entry]
        receipt.update(
            effective=True,
            trainer_step=step,
            checkpoint=str(checkpoint),
            adapter_sha256=file_sha256(checkpoint / "adapter_model.safetensors"),
            delta=adapter_delta(checkpoint, None if prior_checkpoint is None else Path(prior_checkpoint)),
            log=logs[-1] if logs else None,
            received_sha256=file_sha256(out / f"received-{step}.json"),
            peak_allocated_gib=received.get("peak_allocated_gib"),
            max_abs_logp_gap=max(r["max_abs_logp_gap"] for r in received["rows"]),
        )
        if receipt["delta"]["l2"] == 0:
            raise ValueError("the optimizer step left the adapter unchanged")
        diagnosis = out / f"diagnostics-{step}.json"
        if diagnosis.is_file():
            receipt["diagnostics_sha256"] = file_sha256(diagnosis)
    receipt["seconds"] = time.monotonic() - started
    write_json(done, receipt)
    commit()
    return receipt
