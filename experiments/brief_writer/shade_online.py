"""Plans 18 and 19: SHADE's online GRPO on Inkling-2-Mini, TRL's GRPOTrainer sampling in-process, GPTTrace rewards.

Halo loads Mini and builds its adapters (plan 19 adds native expert adapters beside attention LoRA); stock TRL runs the
loop SHADE ran. Plan 18 rewards GPTTrace's human log-odds, plan 19 a sigmoid around a moving target on the
length-adjusted margin, plan 19a a capped utility of it with guards. Plan 19's writers also answer validation briefs
here, in-process.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import median

import torch
import yaml
from datasets import Dataset
from generate import assignment_seed, completion_fields, parse_completion, render_prompt
from peft import get_peft_model
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json
from shade_online_eval import repetition, type_token_ratio
from shade_online_protocol import ARMS, PROTOCOL, PROTOCOL_PATH, SEED, WHOLE_GROUPS, generation_order
from shade_reward import MIN_WORDS, control_permutation
from transformers import GenerationConfig, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.utils import split_tensor_dict

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE, DEFAULT_MAX_SHARD_SIZE
from halo.checkpoint.parallel.adapters import restore_adapters, save_peft_adapters
from halo.checkpoint.parallel.context import CheckpointContext
from halo.distributed.expert_parallel.moe_layer.expert_lora import (
    install_ep_aware_disable_adapter,
    model_has_expert_lora,
)
from halo.model_loading.parallel.peft_setup import apply_expert_lora_trainability

REWARD = PROTOCOL["reward"]
KINDS = ("valid", "short", "cut")
# The most rows one in-process generation batch takes; plan 18's benchmark peaked at 63.9 GiB at 64 rows.
GENERATION_ROWS = 64


def classify(tokenizer, ids, budget):
    """One draw read at token boundaries: ``valid`` (complete, 150+ visible words), ``short`` (complete, fewer
    words or empty) or ``cut`` (stopped by the budget or unparsable)."""
    text, status, reasoning, stop = parse_completion(tokenizer, ids, budget)
    words = len(text.split())
    if status == "ok" and words >= MIN_WORDS:
        kind = "valid"
    elif status in ("ok", "empty"):
        kind = "short"
    else:
        kind = "cut"
    return {"kind": kind, "text": text, "status": status, "stop": stop, "words": words, "reasoning_tokens": reasoning}


def group_rewards(kinds, margins, arm, *, group_id, step):
    """One brief's rewards: ``-margin`` for a valid draw (arm A permutes these among the valid draws), the group's
    lowest valid reward for a short draw, and ``None`` for a cut draw or when no draw is valid.

    TRL leaves a ``None`` out of the group's mean and standard deviation and gives its draw advantage 0.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    valid = [i for i, kind in enumerate(kinds) if kind == "valid"]
    own = [-margins[i] for i in valid]
    if arm == "A":
        order = control_permutation(SEED, group_id, step, len(own))
        own = [own[p] for p in order]
    rewards = [None] * len(kinds)
    for i, reward in zip(valid, own, strict=True):
        rewards[i] = reward
    floor = min(own) if own else None
    return [floor if kind == "short" else reward for kind, reward in zip(kinds, rewards, strict=True)]


def adjusted_margins(margins, words, slope):
    """Each scored draw's margin moved along the parent's length fit to its group's median length:
    ``m + slope * ln(words / median)`` over the draws with a margin, ``None`` elsewhere."""
    scored = [w for m, w in zip(margins, words, strict=True) if m is not None]
    if not scored:
        return list(margins)
    middle = median(scored)
    return [None if m is None else m + slope * math.log(w / middle) for m, w in zip(margins, words, strict=True)]


def boundary_rewards(kinds, adjusted, tau, temperature):
    """Plan 19's rewards for one brief: ``sigmoid((tau - m_adj) / temperature)`` for a valid draw, the group's lowest
    valid reward for a short one, ``None`` for a cut draw or when no draw is valid."""
    own = {i: 1 / (1 + math.exp((adjusted[i] - tau) / temperature)) for i, k in enumerate(kinds) if k == "valid"}
    floor = min(own.values()) if own else None
    return [own.get(i) if k == "valid" else floor if k == "short" else None for i, k in enumerate(kinds)]


def log_sigmoid(z):
    return min(z, 0.0) - math.log1p(math.exp(-abs(z)))


def capped_rewards(kinds, adjusted, guarded, tau, temperature):
    """Plan 19a's rewards for one brief: ``log sigmoid((tau - m_adj) / temperature)`` for a valid draw no guard
    refused; the group's lowest valid utility for a short draw and for a valid draw a guard refused; ``None`` for a cut
    draw or when no draw is valid."""
    utility = {i: log_sigmoid((tau - adjusted[i]) / temperature) for i, k in enumerate(kinds) if k == "valid"}
    floor = min(utility.values()) if utility else None
    return [
        None if floor is None or k == "cut" else floor if k == "short" or guarded[i] else utility[i]
        for i, k in enumerate(kinds)
    ]


class BoundaryTarget:
    """Plan 19's reward rule: ``temperature``, the length fit's ``slope`` and the moving target ``tau``, a quantile of
    the last ``window`` valid length-adjusted margins seen before the current generation batch, or the batch's own
    before any history."""

    def __init__(self, quantile, window, temperature, slope, history=()):
        self.quantile, self.window, self.temperature, self.slope = quantile, window, temperature, slope
        self.history = list(history)[-window:]

    def tau(self, batch):
        values = sorted(self.history or batch)
        return values[min(len(values) - 1, int(self.quantile * len(values)))]

    def extend(self, batch):
        self.history = (self.history + list(batch))[-self.window :]

    def assign(self, groups):
        """Rewards and journal fields of a generation batch's ``groups`` (``kinds``, ``margins``, ``words``)."""
        adjusted = [adjusted_margins(g["margins"], g["words"], self.slope) for g in groups]
        batch = [a for group in adjusted for a in group if a is not None]
        tau = self.tau(batch) if batch else None
        rewards = [
            r
            for g, a in zip(groups, adjusted, strict=True)
            for r in boundary_rewards(g["kinds"], a, tau, self.temperature)
        ]
        self.extend(batch)
        return rewards, [{"adjusted_margin": a, "tau": tau} for group in adjusted for a in group]


class CappedRule:
    """Plan 19a's reward rule: the capped utility of the margin adjusted by its brief kind's length slope, with the
    guards the parent's calibration set per kind (``word_band``, ``repetition_3_limit``, ``ttr_200_floor``)."""

    def __init__(self, tau, temperature, calibration):
        self.tau, self.temperature, self.calibration = tau, temperature, calibration

    def guard(self, text, words, kind):
        """The first guard ``text`` fails, or ``None``."""
        limits = self.calibration[kind]
        low, high = limits["word_band"]
        if not low <= words <= high:
            return "words"
        if repetition(text, 3) > limits["repetition_3_limit"]:
            return "repetition"
        if type_token_ratio(text) < limits["ttr_200_floor"]:
            return "lexical_variety"
        return None

    def assign(self, groups):
        """Rewards and journal fields of a generation batch's ``groups`` (``kinds``, ``margins``, ``words``,
        ``texts`` and the brief's ``kind``)."""
        rewards, extras = [], []
        for g in groups:
            adjusted = adjusted_margins(g["margins"], g["words"], self.calibration[g["kind"]]["slope"])
            guards = [
                self.guard(t, w, g["kind"]) if k == "valid" else None
                for k, t, w in zip(g["kinds"], g["texts"], g["words"], strict=True)
            ]
            own = capped_rewards(g["kinds"], adjusted, guards, self.tau, self.temperature)
            rewards += own
            extras += [
                {
                    "brief_kind": g["kind"],
                    "adjusted_margin": a,
                    "utility": None if a is None else log_sigmoid((self.tau - a) / self.temperature),
                    "guard": guard,
                }
                for a, guard in zip(adjusted, guards, strict=True)
            ]
        return rewards, extras


class GPTTraceReward:
    """TRL reward function over whole groups: GPTTrace reads every valid draw once, then the protocol's rule assigns,
    plan 18's ``group_rewards`` or a ``target`` rule's (plan 19's ``BoundaryTarget``, plan 19a's ``CappedRule``).

    ``scorer`` maps texts to document margins. ``journal`` receives one record per draw and the draw's private text.
    """

    def __init__(self, arm, tokenizer, scorer, budget, num_generations, journal, target=None):
        self.__name__ = "gpttrace"
        self.arm, self.tokenizer, self.scorer = arm, tokenizer, scorer
        self.budget, self.num_generations, self.journal = budget, num_generations, journal
        self.target = target

    def __call__(self, prompts, completions, completion_ids, group_id, trainer_state, **kwargs):
        size, n = self.num_generations, len(completion_ids)
        if n % size or any(len(set(group_id[i : i + size])) != 1 for i in range(0, n, size)):
            raise ValueError("a generation batch must hold whole groups of draws in order")
        step = trainer_state.global_step
        draws = [classify(self.tokenizer, ids, self.budget) for ids in completion_ids]
        valid = [i for i, d in enumerate(draws) if d["kind"] == "valid"]
        margins = dict(zip(valid, self.scorer([draws[i]["text"] for i in valid]) if valid else [], strict=True))
        brief_kinds = kwargs.get("kind") or [None] * n
        groups = [
            {
                "kinds": [draws[i]["kind"] for i in range(start, start + size)],
                "margins": [margins.get(i) for i in range(start, start + size)],
                "words": [draws[i]["words"] for i in range(start, start + size)],
                "texts": [draws[i]["text"] for i in range(start, start + size)],
                "kind": brief_kinds[start],
                "group_id": group_id[start],
            }
            for start in range(0, n, size)
        ]
        if self.target is None:
            rewards = [
                r
                for g in groups
                for r in group_rewards(g["kinds"], g["margins"], self.arm, group_id=g["group_id"], step=step)
            ]
            extras = [{}] * n
        else:
            rewards, extras = self.target.assign(groups)
        self.journal(
            [
                {
                    "arm": self.arm,
                    "step": step,
                    "group_id": group_id[i],
                    "id": kwargs["id"][i],
                    "draw": i % size,
                    **{k: v for k, v in d.items() if k != "text"},
                    "output_tokens": len(completion_ids[i]),
                    "completion_sha256": json_digest(list(completion_ids[i])),
                    "text_sha256": sha256_text(d["text"]),
                    "gpttrace": margins.get(i),
                    **extras[i],
                    "reward": rewards[i],
                }
                for i, d in enumerate(draws)
            ],
            [{"step": step, "text_sha256": sha256_text(d["text"]), "text": d["text"]} for d in draws],
        )
        return rewards


def group_shuffled(batch, size):
    """A generation batch with its groups of ``size`` consecutive rows permuted whole, each group's rows kept together
    in order; TRL's ``shuffle_sequence_dict`` permutes rows."""
    rows = len(next(v for v in batch.values() if v is not None))
    order = (torch.randperm(rows // size)[:, None] * size + torch.arange(size)).flatten()

    def permute(value):
        if value is None or (isinstance(value, torch.Tensor) and value.ndim == 0):
            return value
        if isinstance(value, torch.Tensor):
            return value[order]
        return [value[i] for i in order]

    return {key: permute(value) for key, value in batch.items()}


class ShadeGRPOTrainer(GRPOTrainer):
    """TRL's GRPOTrainer, refusing a generation batch whose prompts would need padding and recording what each loss
    call receives. Under a protocol with ``whole_groups_per_step``, each optimizer step takes one brief's draws."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if WHOLE_GROUPS and self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps != (
            self.num_generations
        ):
            raise ValueError("one brief per optimizer step needs batch size x accumulation = draws per brief")
        self.received = []
        if model_has_expert_lora(self.model):
            # PEFT's wrap froze every parameter outside its tuner layers, the native expert adapters among them; the
            # optimizer, built at train(), takes what requires a gradient.
            apply_expert_lora_trainability(self.model)
            # TRL's reference pass runs under this PeftModel's disable_adapter(), which knows only PEFT's adapters.
            install_ep_aware_disable_adapter(self.model)

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        # Left padding would reach Mini's short convolutions, which read the tokens before each position.
        if len({len(ids) for ids in prompt_ids}) != 1:
            raise ValueError("a generation batch must share one prompt length; pair the briefs by token length")
        started = time.monotonic()
        result = super()._generate_single_turn(prompt_ids, images, multimodal_fields, num_generations, has_tool_images)
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["shade/generation_seconds"].append(time.monotonic() - started)
        self._metrics[mode]["shade/generated_tokens"].append(sum(len(c) for c in result[0]))
        return result

    def _prepare_inputs(self, generation_batch):
        # TRL's training branch, with the row shuffle replaced by a whole-group one: accumulation then gathers one
        # brief's draws into each optimizer step, whose shared prompt gradient cancels inside the step.
        if not (WHOLE_GROUPS and self.model.training):
            return super()._prepare_inputs(generation_batch)
        every = self.args.steps_per_generation * self.num_iterations
        if self._step % every == 0 or self._buffered_inputs is None:
            batch = group_shuffled(self._generate_and_score_completions(generation_batch), self.num_generations)
            self._buffered_inputs = split_tensor_dict(batch, self.args.steps_per_generation)
        return self._buffered_inputs[self._step % self.args.steps_per_generation]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training:
            mask = inputs["completion_mask"].bool()
            for i in range(inputs["completion_ids"].size(0)):
                ids = inputs["completion_ids"][i][mask[i]]
                self.received.append(
                    {
                        "step": self.state.global_step,
                        "prompt_sha256": json_digest(
                            inputs["prompt_ids"][i][inputs["prompt_mask"][i].bool()].tolist()
                        ),
                        "completion_sha256": json_digest(ids.tolist()),
                        "advantage": float(inputs["advantages"][i]),
                        "supervised_tokens": int(mask[i].sum()),
                    }
                )
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


class Ledger(TrainerCallback):
    """Appends every log to ``metrics.jsonl``, every loss receipt to ``received.jsonl`` and every saved adapter's
    digest to ``saved.jsonl``, beside Halo's mixed adapter where the model trains expert adapters, then calls
    ``commit``."""

    def __init__(self, out, trainer_ref, commit, parallelism_config=None):
        self.out, self.trainer_ref, self.commit = out, trainer_ref, commit
        self.parallelism_config = parallelism_config

    def _append(self, name, rows):
        with (self.out / name).open("a") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._append("metrics.jsonl", [{"step": state.global_step, "time": time.time(), **(logs or {})}])
        trainer = self.trainer_ref()
        self._append("received.jsonl", trainer.received)
        trainer.received = []

    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        halo = save_halo_adapter(self.trainer_ref().model, self.parallelism_config, checkpoint)
        self._append(
            "saved.jsonl",
            [
                {
                    "step": state.global_step,
                    "checkpoint": str(checkpoint),
                    "adapter_sha256": file_sha256(checkpoint / ADAPTER_SAFETENSORS_FILE),
                    **({"halo_adapter_sha256": halo} if halo else {}),
                    "time": time.time(),
                }
            ],
        )
        self.commit()


def halo_adapter_dir(folder):
    """Where the checkpoint ``folder``'s Halo adapter lives: beside it, since a Trainer resume loads every adapter
    subdirectory of a checkpoint as one more PEFT adapter, and outside the ``checkpoint-*`` names its rotation reads."""
    folder = Path(folder)
    return folder.with_name(f"halo-adapter-{folder.name}")


def save_halo_adapter(model, parallelism_config, folder):
    """Write Halo's mixed adapter (``save_peft_adapters``: both halves at their live dtype, the experts under Halo's
    ``.experts.<attr>.lora_{A,B}`` keys) of the checkpoint ``folder`` to :func:`halo_adapter_dir` and return its
    weights' sha256; ``None``, writing nothing, for a model without expert adapters, whose whole adapter TRL saves."""
    if not model_has_expert_lora(model):
        return None
    target = halo_adapter_dir(folder)
    context = CheckpointContext(
        model=model,
        parallelism_config=parallelism_config,
        has_ep_layers=True,
        toolkit_fsdp2=False,
        accelerate_manages_fsdp=False,
        is_save_rank=True,
        max_shard_size=DEFAULT_MAX_SHARD_SIZE,
        save_sharded_ep=False,
        has_expert_lora=True,
        cp_wrapper=None,
        tokenizer=None,
        training_checkpoint=True,
    )
    save_peft_adapters(context, str(target))
    return file_sha256(target / ADAPTER_SAFETENSORS_FILE)


def restore_halo_adapter(model, folder):
    """Load both halves of the checkpoint ``folder``'s Halo adapter into the live PeftModel; Halo refuses another
    layout or scaling."""
    if restore_adapters(str(halo_adapter_dir(folder)), model, is_cp_mode=False) is None:
        raise FileNotFoundError(f"{halo_adapter_dir(folder)} holds no adapter")


def draw_journal(out):
    """Appends reward records to ``draws.jsonl`` and the private texts to ``texts.jsonl``."""

    def write(records, texts):
        for name, rows in (("draws.jsonl", records), ("texts.jsonl", texts)):
            with (out / name).open("a") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    return write


def gpttrace_scorer(folder, device):
    """Document margins of texts under the pinned GPTTrace, every window of each text read."""
    from shade_detector import load_gpttrace  # noqa: PLC0415 -- loads the detector weights, GPU image only
    from shade_scoring import score_documents  # noqa: PLC0415

    components = load_gpttrace(folder, device)

    def score(texts):
        readings = score_documents(texts, components, device)
        bad = [r["status"] for r in readings if r["status"] != "ok"]
        if bad:
            raise ValueError(f"GPTTrace returned no usable reading for {len(bad)} draws: {sorted(set(bad))}")
        return [r["score"] for r in readings]

    return score


def training_rows(rows):
    """TRL's conversational prompt rows, the brief identity kept for the reward function."""
    return Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "group_id": r["group_id"],
                "id": r["id"],
                **({"kind": r["kind"]} if "kind" in r else {}),
            }
            for r in rows
        ]
    )


def halo_config(out, parent):
    """The Halo YAML that loads the parent writer and sets the protocol's LoRA; Halo trains nothing from it."""
    lora = PROTOCOL["lora"]
    return {
        "model_name_or_path": str(parent),
        "dataset": str(out / "unused"),
        "output_dir": str(out / "halo-load"),
        "pad_token": PROTOCOL["pad_token"],
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": lora["r"],
        "lora_alpha": lora["alpha"],
        "lora_dropout": lora["dropout"],
        "lora_target_modules": lora["target_modules"],
        "bf16": True,
        "seed": SEED,
        "report_to": "none",
        "gradient_checkpointing": True,
    }


def grpo_config(out, max_steps, **overrides):
    """The protocol's TRL settings; ``overrides`` serve the CPU tests only."""
    settings = {
        **PROTOCOL["grpo"],
        "output_dir": str(out / "checkpoints"),
        "max_steps": max_steps,
        "seed": SEED,
        "data_seed": SEED,
        "bf16": True,
        "report_to": "none",
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_only_model": False,
        "disable_tqdm": True,
    }
    return GRPOConfig(**{**settings, **overrides})


def verify_prompts(trainer, tokenizer, rows):
    """TRL's prompt tokens equal the pool's rendered prompts and their recorded lengths."""
    template = sha256_text(tokenizer.get_chat_template())
    if template != PROTOCOL["pool"]["tokenizer_template_sha256"]:
        raise ValueError("the writer's chat template differs from the one the pool was paired under")
    batch = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    found, _, _ = trainer._tokenize_prompts(batch)
    for row, ids in zip(rows, found, strict=True):
        if list(ids) != render_prompt(tokenizer, row, return_dict=False) or len(ids) != row["prompt_tokens"]:
            raise ValueError(f"{row['id']}: TRL renders other prompt tokens than the pool")


def _complete(entry):
    """Whether a ``saved.jsonl`` entry's checkpoint is on disk as saved: TRL's state, its adapter and Halo's."""
    path = Path(entry["checkpoint"])
    return (
        (path / "trainer_state.json").is_file()
        and file_sha256(path / ADAPTER_SAFETENSORS_FILE) == entry["adapter_sha256"]
        and (
            "halo_adapter_sha256" not in entry
            or file_sha256(halo_adapter_dir(path) / ADAPTER_SAFETENSORS_FILE) == entry["halo_adapter_sha256"]
        )
    )


def latest_checkpoint(out):
    """The newest checkpoint the ledger recorded as completely saved, or ``None``."""
    ledger = out / "saved.jsonl"
    if not ledger.is_file():
        return None
    return next((Path(e["checkpoint"]) for e in reversed(read_jsonl(ledger)) if _complete(e)), None)


def saved_checkpoint(out, step):
    """The checkpoint of ``step`` with the ledger entry that verifies it; raises unless it is complete."""
    entry = next((e for e in read_jsonl(out / "saved.jsonl") if e["step"] == step), None)
    if entry is None or not _complete(entry):
        raise ValueError(f"{out} holds no completely saved checkpoint of step {step}")
    return Path(entry["checkpoint"]), entry


def rewind_ledgers(out, step):
    """Drop the ledger rows a failed attempt wrote after checkpoint ``step``, so a resumed run records one trajectory:
    draws, texts and loss receipts from steps before it, logs and saves up to it."""
    for name, keep in (
        ("draws.jsonl", step.__gt__),
        ("texts.jsonl", step.__gt__),
        ("received.jsonl", step.__gt__),
        ("metrics.jsonl", step.__ge__),
        ("saved.jsonl", step.__ge__),
    ):
        path = out / name
        if path.is_file():
            rows = [line for line in path.read_text().splitlines(keepends=True) if keep(json.loads(line)["step"])]
            path.write_text("".join(rows))


def boundary_target(out, reward=REWARD):
    """Plan 19's reward rule, its target's history rebuilt from the draws the ledger kept; ``None`` under plan 18's."""
    if "tau_quantile" not in reward:
        return None
    ledger = out / "draws.jsonl"
    rows = read_jsonl(ledger) if ledger.is_file() else []
    return BoundaryTarget(
        reward["tau_quantile"],
        reward["tau_window"],
        reward["temperature"],
        reward["length_slope"],
        [r["adjusted_margin"] for r in rows if r["adjusted_margin"] is not None],
    )


def capped_rule(reward=REWARD):
    """Plan 19a's reward rule with the parent's calibration file the protocol names; ``None`` under earlier plans."""
    if "calibration" not in reward:
        return None
    path = PROTOCOL_PATH.with_name(reward["calibration"])
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is missing: run the controller's calibrate stage before training")
    found = json.loads(path.read_text())
    if (
        found["protocol"] != PROTOCOL_PATH.name
        or found["pool_calibration_sha256"] != PROTOCOL["pool"]["calibration_sha256"]
    ):
        raise ValueError(f"{path.name} was calibrated for another protocol or calibration pool")
    return CappedRule(reward["tau"], reward["temperature"], found["kinds"])


def reward_rule(out, reward=REWARD):
    """The protocol's reward rule: plan 19a's capped rule, plan 19's boundary target, or ``None`` for plan 18's."""
    return capped_rule(reward) or boundary_target(out, reward)


def load_policy(out, parent):
    """Mini and its tokenizer through Halo's loader, the LoRA config Halo builds for it (after peeling expert targets
    into native expert adapters, zero-initialized) and the run's ``ParallelismConfig``."""
    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # noqa: PLC0415
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.entrypoints.model_setup import (  # noqa: PLC0415
        default_padded_attn_implementation,
        load_model_and_tokenizer,
    )
    from halo.entrypoints.script import init_training_script, parse_script_args  # noqa: PLC0415
    from halo.model_loading.parallel.peft_setup import configure_adapter_training  # noqa: PLC0415
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer  # noqa: PLC0415

    path = out / "halo-load.yaml"
    path.write_text(yaml.safe_dump(halo_config(out, parent), sort_keys=True))
    argv, sys.argv = sys.argv, [sys.argv[0], str(path)]
    try:
        args, config, model_config, dist_args = parse_script_args(
            OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
        )
    finally:
        sys.argv = argv
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="shade-online", trainer_cls=OfflineGRPOTrainer
    )
    attn = default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks, context_parallel=False)
    model, tokenizer = load_model_and_tokenizer(context, config, model_config, args, attn_default=attn)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    return model, tokenizer, peft_config, context.parallelism_config


def build_trainer(
    model,
    tokenizer,
    peft_config,
    reward,
    rows,
    args,
    out,
    commit,
    trainer_cls=ShadeGRPOTrainer,
    parallelism_config=None,
):
    # Generation stops at the end-of-text token alone, as the vLLM rollouts did; nothing saved with the parent applies.
    model.generation_config = GenerationConfig(
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id
    )
    trainer = trainer_cls(
        model=model,
        reward_funcs=[reward],
        args=args,
        train_dataset=training_rows(rows),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.add_callback(Ledger(out, lambda: trainer, commit, parallelism_config))
    return trainer


def adapter_movement(model):
    """The largest ``|B|`` of the attention and of the expert adapters; both start at zero, so a nonzero one moved."""
    found = {"attention": 0.0, "experts": 0.0}
    for name, param in model.named_parameters():
        half = "experts" if name.endswith("_lora_B") else "attention" if ".lora_B." in name else None
        if half:
            found[half] = max(found[half], float(param.detach().abs().max()))
    return found


def run(arm, out, parent, detector, pool_rows, max_steps, commit=lambda: None):
    """Train ``arm`` for ``max_steps`` optimizer steps into ``out``, resuming from its last complete checkpoint."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model, tokenizer, peft_config, parallelism_config = load_policy(out, parent)
    loaded = time.monotonic() - started
    budget = PROTOCOL["grpo"]["max_completion_length"]
    resume = latest_checkpoint(out)
    if resume:
        rewind_ledgers(out, int(resume.name.removeprefix("checkpoint-")))
    reward = GPTTraceReward(
        arm,
        tokenizer,
        gpttrace_scorer(detector, "cuda"),
        budget,
        PROTOCOL["grpo"]["num_generations"],
        draw_journal(out),
        reward_rule(out),
    )
    rows = generation_order(pool_rows)
    trainer = build_trainer(
        model,
        tokenizer,
        peft_config,
        reward,
        rows,
        grpo_config(out, max_steps),
        out,
        commit,
        parallelism_config=parallelism_config,
    )
    verify_prompts(trainer, tokenizer, rows)
    # TRL's resume reloads the attention adapter and the optimizer, whose state covers the expert adapters too.
    if resume and model_has_expert_lora(trainer.model):
        restore_halo_adapter(trainer.model, resume)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    final = out / "final"
    trainer.save_model(str(final))
    halo = save_halo_adapter(trainer.model, parallelism_config, final)
    receipt = {
        "arm": arm,
        "max_steps": max_steps,
        "global_step": trainer.state.global_step,
        "resumed_from": str(resume) if resume else None,
        "load_seconds": loaded,
        "seconds": time.monotonic() - started,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "final_adapter_sha256": file_sha256(final / ADAPTER_SAFETENSORS_FILE),
        **({"final_halo_adapter_sha256": halo} if halo else {}),
        "adapter_movement": adapter_movement(trainer.model),
        "protocol_sha256": file_sha256(PROTOCOL_PATH),
        **(
            {"calibration_sha256": file_sha256(PROTOCOL_PATH.with_name(REWARD["calibration"]))}
            if "calibration" in REWARD
            else {}
        ),
    }
    write_json(out / f"run-{trainer.state.global_step}.json", receipt)
    commit()
    return receipt


def load_writer(out, parent, checkpoint=None):
    """The parent through ``load_policy``, with ``checkpoint``'s attention and expert adapters restored when given,
    in eval mode; and its tokenizer."""
    model, tokenizer, peft_config, _ = load_policy(out, parent)
    if checkpoint is not None:
        model = get_peft_model(model, peft_config)
        restore_halo_adapter(model, checkpoint)
    model.eval()
    return model, tokenizer


def _completion(row, eos):
    """A generated row up to its first end-of-text token, kept; HF pads a finished row with pad tokens."""
    return row[: row.index(eos) + 1] if eos in row else row


@torch.inference_mode()
def generate_inprocess(model, tokenizer, rows, seed, decoding, done=(), on_batch=lambda records: None):
    """One answer per row (``id``, ``group_id``, ``prompt``) by HF ``generate`` at ``decoding`` (temperature, top_p,
    top_k, max_tokens), as records ``shade_online_eval.answers`` reads, skipping the ids in ``done``.

    Rows of one prompt length share a batch of up to ``GENERATION_ROWS``, so no prompt is padded. HF draws a batch from
    one generator, so a row cannot keep vLLM's own seed: each batch is seeded by ``assignment_seed(seed, its ids)``,
    which the records carry as ``batch_seed``, and a row's answer depends on its batch mates."""
    eos, budget = tokenizer.eos_token_id, decoding["max_tokens"]
    config = GenerationConfig(
        do_sample=True,
        temperature=decoding["temperature"],
        top_p=decoding["top_p"],
        top_k=decoding["top_k"],
        max_new_tokens=budget,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompts = {r["id"]: render_prompt(tokenizer, r, return_dict=False) for r in rows if r["id"] not in done}
    by_length = {}
    for row in rows:
        if row["id"] in prompts:
            by_length.setdefault(len(prompts[row["id"]]), []).append(row)
    records = []
    for length, group in by_length.items():
        for start in range(0, len(group), GENERATION_ROWS):
            batch = group[start : start + GENERATION_ROWS]
            batch_seed = assignment_seed(seed, "|".join(r["id"] for r in batch))
            set_seed(batch_seed)
            ids = torch.tensor([prompts[r["id"]] for r in batch], device=model.device)
            begun = time.monotonic()
            sequences = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
            seconds = time.monotonic() - begun
            found = []
            for row, sequence in zip(batch, sequences.tolist(), strict=True):
                fields = completion_fields(tokenizer, _completion(sequence[length:], eos), budget, length)
                found.append(
                    {
                        "kind": "probe",
                        "id": row["id"],
                        "group_id": row["group_id"],
                        "batch_seed": batch_seed,
                        "batch_rows": len(batch),
                        "batch_seconds": seconds,
                        **fields,
                        "visible_words": len(fields["text"].split()),
                    }
                )
            on_batch(found)
            records += found
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--parent", type=Path, required=True, help="the merged step-875 writer")
    cli.add_argument("--detector", type=Path, required=True, help="the pinned GPTTrace release folder")
    cli.add_argument("--pool", type=Path, required=True, help="the frozen training briefs")
    cli.add_argument("--max-steps", type=int, required=True)
    options = cli.parse_args()
    run(
        options.arm,
        options.out,
        options.parent,
        options.detector,
        read_jsonl(options.pool),
        options.max_steps,
    )
