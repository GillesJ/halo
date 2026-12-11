"""Replay iteration 17's durable per-update history of each arm into its private W&B run."""

import argparse
import json
import os
from pathlib import Path

from paper_metrics import PROJECT, private_project
from records import json_digest


def scalars(entry):
    """The monitoring scalars of one update's controller record."""
    train, rollout = entry["train"], entry["rollout"]
    summary = train.get("summary", {})
    log = train.get("log") or {}
    row = {
        "update": entry["update"],
        "trainer_step": train["trainer_step"],
        "effective": int(train["effective"]),
        "supervised_tokens": train["supervised_tokens"],
        "loss": log.get("loss"),
        "grad_norm": log.get("grad_norm"),
        "learning_rate": log.get("learning_rate"),
        "adapter_delta_l2": (train.get("delta") or {}).get("l2"),
        "max_abs_logp_gap": train.get("max_abs_logp_gap"),
        "peak_allocated_gib": train.get("peak_allocated_gib"),
        "train_seconds": train.get("train_seconds"),
        "update_seconds": train.get("seconds"),
        "score_seconds": train["scoring"]["seconds"],
        "scored_documents": train["scoring"]["scored"],
        "rollout_seconds": rollout.get("seconds"),
        "rollout_generated_tokens": rollout.get("generated_tokens"),
        "export_seconds": entry["export"].get("seconds"),
    }
    for key in (
        "reward_mean",
        "reward_std",
        "advantage_abs_mean",
        "groups_below_std_eps",
        "tied_groups",
        "zero_advantage_rows",
        "masked_rows",
        "gpttrace_mean",
    ):
        row[key] = summary.get(key)
    row["visible_words_mean"] = summary.get("visible_words_mean")
    for kind, n in summary.get("kinds", {}).items():
        row[f"draws/{kind}"] = n
    for reason, n in summary.get("stop_reasons", {}).items():
        row[f"stop/{reason}"] = n
    return {k: v for k, v in row.items() if v is not None}


def sync(root, arm, *, offline=False):
    import wandb  # noqa: PLC0415 -- the replay runs only where W&B is installed

    entity = os.getenv("WANDB_ENTITY")
    if not offline:
        api = wandb.Api(timeout=15)
        entity = entity or api.viewer.username
        private_project(api, entity)
    folder = root / f"arm-{arm}"
    rows = [scalars(json.loads(line)) for line in (folder / "metrics.jsonl").open()]
    forgetting = (
        [json.loads(line) for line in (folder / "forgetting.jsonl").open()]
        if (folder / "forgetting.jsonl").is_file()
        else []
    )
    by_update = {r["update"]: r for r in rows}
    for event in forgetting:
        target = by_update.get(event["step"])  # the probes measure the policy after that update
        if target is not None:
            for capability in ("narrative", "instruction"):
                target[f"probes/{capability}"] = event["counts"][capability]
    run = wandb.init(
        project=PROJECT,
        entity=entity,
        group="iteration-17",
        name=f"iteration-17-{arm}",
        id=json_digest(["iteration-17", arm])[:20],
        resume="allow",
        mode="offline" if offline else "online",
        dir=folder,
        settings=wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False),
    )
    sent = run.step - 1
    for update in sorted(by_update):
        if update > sent:
            run.log(by_update[update], step=update)
    url = None if offline else run.url
    run.finish()
    return url


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("arms", nargs="+", choices=("A", "B", "S"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    for arm in args.arms:
        print(arm, sync(args.root, arm, offline=args.offline))  # noqa: T201
