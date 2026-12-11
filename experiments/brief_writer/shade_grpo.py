"""One Halo offline-GRPO update on rows that already hold the sampled token IDs of iteration 17."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from records import json_digest, write_json
from trl.trainer.utils import pad

import halo
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.entrypoints.model_setup import (
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

# The base constructor tokenizes its text dataset; this row stands in until the sampled rows replace it.
PLACEHOLDER = {"prompt": "placeholder", "completions": ["placeholder"], "rewards": [0.0]}
ROW_COLUMNS = (
    "prompt_input_ids",
    "completion_input_ids",
    "group_id",
    "group_size",
    "advantage",
    "behavior_logps",
    "row_index",
)


@dataclass
class SampledTokenCollator(OfflineGRPODataCollatorWithPadding):
    """Halo's offline-GRPO batch plus each row's index and its sampling log-probs, right-padded like completions."""

    def __call__(self, features):
        batch = super().__call__(features)
        values = [torch.tensor(f["behavior_logps"] or [0.0], dtype=torch.float32) for f in features]
        batch["behavior_logps"] = pad(values, padding_value=0.0)
        batch["row_index"] = torch.tensor([f["row_index"] for f in features])
        return batch


class SampledTokenGRPOTrainer(OfflineGRPOTrainer):
    """Halo's offline GRPO on pre-tokenized rows; records what each loss call received."""

    def __init__(self, *args, sampled_rows: Dataset, **kwargs):
        missing = set(ROW_COLUMNS) - set(sampled_rows.column_names)
        if missing:
            raise ValueError(f"sampled rows lack {sorted(missing)}")
        super().__init__(*args, train_dataset=Dataset.from_list([PLACEHOLDER]), **kwargs)
        self.train_dataset = sampled_rows
        self._cache_group_ids(sampled_rows, None)
        self.data_collator = SampledTokenCollator(pad_token_id=self.padding_value)
        self.received = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        behavior = inputs.pop("behavior_logps")
        rows = inputs.pop("row_index")
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if model.training:
            self._record(inputs, rows, behavior)
        return loss

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, vision_inputs):
        self._last_logps = super()._get_per_token_logps(
            model, input_ids, attention_mask, logits_to_keep, vision_inputs
        )
        return self._last_logps

    def _record(self, inputs, rows, behavior):
        """Per row: the received IDs' digests, advantage, supervised count and sampler-to-trainer log-prob gaps."""
        mask = inputs["completion_attention_mask"].bool()
        logps = self._last_logps.detach().float()
        width = logps.size(1)
        behavior = behavior.to(logps.device)[:, :width]
        for i, row in enumerate(rows.tolist()):
            keep = mask[i, :width]
            prompt = inputs["prompt_input_ids"][i][inputs["prompt_attention_mask"][i].bool()].tolist()
            gaps = (logps[i] - behavior[i])[keep]
            self.received.append(
                {
                    "step": self.state.global_step + 1,
                    "row_index": row,
                    "advantage": float(inputs["advantage"][i]),
                    "group_id": int(inputs["group_id"][i]),
                    "prompt_sha256": json_digest(prompt),
                    "completion_sha256": json_digest(inputs["completion_input_ids"][i][keep].tolist()),
                    "supervised_tokens": int(keep.sum()),
                    "train_logp_sum": float(logps[i][keep].sum()),
                    "behavior_logp_sum": float(behavior[i][keep].sum()),
                    "max_abs_logp_gap": float(gaps.abs().max()) if gaps.numel() else 0.0,
                    "mean_ratio": float(gaps.exp().mean()) if gaps.numel() else None,
                }
            )


def load_request(path):
    """The update's sampled rows as a dataset and its optional diagnostics request."""
    request = json.loads(Path(path).read_text())
    if not request["rows"]:
        raise ValueError("an update needs at least one sampled row")
    return Dataset.from_list(request["rows"]), request.get("diagnostics")


@torch.no_grad()
def completion_logps(model, prefix, completion):
    """Per-token log-probabilities of ``completion`` after ``prefix`` under ``model``."""
    device = next(model.parameters()).device
    ids = torch.tensor([prefix + completion], device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1 : -1].float()
    return torch.log_softmax(logits, dim=-1).gather(1, ids[0, len(prefix) :, None]).squeeze(1)


def diagnose(model, request):
    """Teacher-forced validation margins and drift on fixed parent draws, under the policy and with adapters off."""
    model.eval()

    def both(prefix, completion):
        policy = completion_logps(model, prefix, completion)
        with model.disable_adapter():
            parent = completion_logps(model, prefix, completion)
        return policy, parent

    validation = []
    for pair in request["validation"]:
        (pc, rc), (pr, rr) = (both(pair["prefix_ids"], pair[side]) for side in ("chosen_ids", "rejected_ids"))
        validation.append(
            {
                "id": pair["id"],
                "policy_chosen": float(pc.sum()),
                "policy_rejected": float(pr.sum()),
                "parent_chosen": float(rc.sum()),
                "parent_rejected": float(rr.sum()),
                "margin": float((pc.sum() - rc.sum()) - (pr.sum() - rr.sum())),
            }
        )
    drift = []
    for row in request["fixed"]:
        policy, parent = both(row["prefix_ids"], row["completion_ids"])
        drift.append(
            {"id": row["id"], "tokens": policy.numel(), "parent_minus_policy": float((parent - policy).sum())}
        )
    return {"validation": validation, "drift": drift}


def main():
    args, config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="shade-grpo", trainer_cls=SampledTokenGRPOTrainer
    )
    if config.kl_beta != 0.0 or context.parallelism_config.is_cp_mode:
        raise ValueError("iteration 17 trains at kl_beta 0 on one card without context parallelism")
    attn = default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks, context_parallel=False)
    model, tokenizer = load_model_and_tokenizer(context, config, model_config, args, attn_default=attn)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    callbacks = configure_balancing_and_build_callbacks(args, config, model, context, generate_callback=None)
    rows, diagnostics = load_request(args.dataset)
    trainer = SampledTokenGRPOTrainer(
        model=model,
        args=config,
        sampled_rows=rows,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    trainer.export_processing_class = load_export_processor(model_config, args, tokenizer)
    run_trainer(trainer, context, method_name="Offline GRPO")
    step = trainer.state.global_step
    write_json(
        Path(config.output_dir) / f"received-{step}.json",
        {
            "rows": trainer.received,
            "halo_path": str(Path(halo.__file__).parent),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )
    if diagnostics is not None:
        write_json(Path(config.output_dir) / f"diagnostics-{step}.json", diagnose(trainer.model, diagnostics))


if __name__ == "__main__":
    with_distributed_teardown(main)()
