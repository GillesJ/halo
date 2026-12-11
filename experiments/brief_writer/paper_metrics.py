"""Scalar-only DPO monitoring in a private W&B project, including replay from a Halo checkpoint."""

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

from records import json_digest, write_json

PROJECT = "halo-inkling-writing"
METRICS = {
    "loss",
    "grad_norm",
    "learning_rate",
    "rewards/chosen",
    "rewards/rejected",
    "rewards/margins",
    "rewards/accuracies",
    "tokens_per_second",
}
STATE_TOKENS = "num_attended_tokens_seen"


def scalar_history(log_history):
    steps = {}
    for entry in log_history:
        step = entry.get("step")
        if type(step) is not int:
            continue
        values = {
            k: v
            for k, v in entry.items()
            if k.removeprefix("eval_") in METRICS and type(v) in (float, int) and math.isfinite(v)
        }
        if values:
            steps.setdefault(step, {}).update(values)
    return [{"step": k, **v} for k, v in sorted(steps.items()) if v]


def recording_callback(folder):
    from transformers import TrainerCallback  # noqa: PLC0415

    class RecordScalars(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = self.call_started = time.monotonic()
            # TRL creates a fresh attended-token counter in each DPO trainer, including on resume.
            self.last_tokens = 0
            self.attempt = time.time_ns()

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() - self.call_started >= 2400:
                control.should_save = control.should_training_stop = True
            if state.global_step == state.max_steps:
                control.should_evaluate = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero:
                return
            entry = state.log_history[-1]
            if STATE_TOKENS in entry and "loss" in entry:
                now = time.monotonic()
                delta = entry[STATE_TOKENS] - self.last_tokens
                if delta >= 0 and now > self.started:
                    entry["tokens_per_second"] = delta / (now - self.started)
                self.started, self.last_tokens = now, entry[STATE_TOKENS]
            write_json(folder / "metrics.json", {"attempt": self.attempt, "steps": scalar_history(state.log_history)})

    return RecordScalars()


def private_project(api, entity):
    from wandb_gql import gql  # noqa: PLC0415

    result = api.client.execute(
        gql("query ProjectAccess($e:String!,$p:String!){project(name:$p,entityName:$e){access}}"),
        {"e": entity, "p": PROJECT},
    )
    project = result.get("project")
    if not project or str(project.get("access")).upper() != "PRIVATE":
        raise ValueError(f"W&B project {entity}/{PROJECT} must exist with private visibility")


def sync(path, run_id, *, watch=False, remote=None, offline=False):
    import wandb  # noqa: PLC0415

    entity = os.getenv("WANDB_ENTITY")
    if not offline:
        api = wandb.Api(timeout=15)
        entity = entity or api.viewer.username
        private_project(api, entity)
    settings = wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False)
    runs, sent = {}, {}

    def publish(name, rows):
        if not rows:
            return
        if name not in runs:
            runs[name] = wandb.init(
                project=PROJECT,
                entity=entity,
                group=run_id,
                name=name,
                id=json_digest([run_id, name])[:20],
                resume="allow",
                mode="offline" if offline else "online",
                reinit="create_new",
                settings=settings,
            )
            sent[name] = runs[name].step - 1
            if not offline:
                print(runs[name].url, flush=True)  # noqa: T201
        for row in rows:
            if row["step"] > sent[name]:
                runs[name].log(row, step=row["step"])
                sent[name] = row["step"]

    def fetch(relative, *, still_training=False):
        try:
            if remote is None:
                return json.loads((path / relative).read_bytes())
            target = "/training-v1/" + (path / relative).as_posix()
            for attempt in range(4):
                try:
                    return json.loads(b"".join(remote.read_file(target)))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # A Modal volume commit can expose an empty or partial read during replacement.
                    if attempt == 3:
                        if still_training:
                            logging.getLogger(__name__).warning(
                                "Incomplete Modal read of %s. Retrying on the next poll.", target
                            )
                            return None
                        raise
                    time.sleep(2)
        except FileNotFoundError:
            return None

    try:
        if path.is_file() and remote is None:
            publish("checkpoint", scalar_history(json.loads(path.read_bytes())["log_history"]))
            return
        while True:
            finished = fetch("trained.json")
            still_training = watch and not finished
            live = fetch("metrics.json", still_training=still_training)
            if live:
                # A rolled-back attempt keeps its own trace. Only checkpoint history enters the authoritative chart.
                rows = live["steps"]
                if rows:
                    # Evaluation can add fields at the same optimizer step. Emit the previous, settled step.
                    publish(f"live-{live['attempt']}", rows[:-1])
            progress = fetch("progress.json", still_training=still_training) or {}
            step = progress.get("last_checkpoint")
            if finished:
                step = finished["steps"]
            if step:
                state = fetch(f"checkpoints/checkpoint-{step}/trainer_state.json", still_training=still_training)
                if state:
                    publish("checkpoint", scalar_history(state["log_history"]))
                    if finished and live:
                        publish(f"live-{live['attempt']}", live["steps"])
            if finished or not watch:
                break
            time.sleep(8)
    finally:
        for run in runs.values():
            run.finish()


def confirm_checkpoint(path, run_id, api, entity):
    """Verify the hosted training and validation curves against the optimizer checkpoint."""
    from wandb.errors import CommError  # noqa: PLC0415

    rows = scalar_history(json.loads(path.read_bytes())["log_history"])
    url = f"{entity}/{PROJECT}/{json_digest([run_id, 'checkpoint'])[:20]}"
    last = rows[-1]["step"]
    for attempt in range(9):
        if attempt:
            api.flush()
        try:
            run = api.run(url)
        except CommError:
            run = None
        if run is not None:
            # A multi-key scan omits steps that have no validation. Read the sparse history in one pass.
            remote = run.scan_history(min_step=0, max_step=last + 1, page_size=1000)
            if scalar_history({**entry, "step": entry["_step"]} for entry in remote) == rows:
                # Resuming a closed run to send zero rows can reset its displayed summary.
                if any(run.summary.get(k) != v for k, v in rows[-1].items()):
                    run.summary.update(rows[-1])
                return run.url
        if attempt == 4:
            sync(path, run_id)
        if attempt < 8:
            time.sleep(8)
    raise RuntimeError(f"W&B history differs from the saved checkpoint for {url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--watch-modal", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    remote = None
    if args.watch_modal:
        import modal  # noqa: PLC0415
        from pull_training import VOLUME  # noqa: PLC0415

        if args.path.is_absolute() or ".." in args.path.parts or not os.environ.get("MODAL_PROFILE"):
            parser.error("set MODAL_PROFILE and give a relative run path")
        remote = modal.Volume.from_name(VOLUME, environment_name="main")
    sync(args.path, args.run_id, watch=args.watch_modal, remote=remote, offline=args.offline)


if __name__ == "__main__":
    main()
