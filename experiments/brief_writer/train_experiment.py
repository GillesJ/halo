"""Run one training stage of the paired Inkling writing experiment inside Halo."""

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from loguru import logger
from paper_collection import PAPER_METHODS, PUBLISHED_METHODS, published_splits, split_folder
from records import file_sha256, json_digest, read_jsonl, write_json, write_jsonl
from writer_release import BASE, REVISION

ROOT = Path("/mnt/results/training-v1")
SNAPSHOT = Path("/mnt/assets/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
SRC = Path("/opt/inkling")
RECIPE = SRC / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"


TRANSFER_METHODS = ("dpo-transfer-random", "dpo-transfer-ranked")


def initial_model(size, method):
    if method in TRANSFER_METHODS:
        return ROOT / "full/dpo-pedrotti/merged"
    return ROOT / size / "sft/merged" if method == "dpo" else SNAPSHOT


def checkpoints(output):
    return sorted(
        (p.parent for p in output.glob("checkpoint-*/trainer_state.json")),
        key=lambda p: int(p.name.split("-")[-1]),
    )


def configuration(method, pilot, model, dataset, output):
    stock = yaml.safe_load(RECIPE.read_text())
    config = {k: stock[k] for k in ("pad_token", "moe_balancing", "use_peft", "lora_dropout", "lora_target_modules")}
    config.update(
        model_name_or_path=str(model),
        dataset=str(dataset),
        output_dir=str(output),
        seed=17,
        data_seed=17,
        bf16=True,
        max_length=3072,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4 if pilot else 8,
        num_train_epochs=1,
        warmup_steps=1 if pilot else 3,
        lr_scheduler_type="cosine",
        logging_steps=1,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        disable_tqdm=True,
        save_strategy="steps",
        save_steps=2 if pilot else 8,
        save_total_limit=2,
        save_only_model=False,
        eval_strategy="no",
        push_to_hub=False,
        report_to="none",
        dataset_num_proc=1,
        reasoning_effort_field="effort",
    )
    if method == "sft":
        config.update(
            conversation_field="messages",
            assistant_message_template=stock["assistant_message_template"],
            packing=False,
            learning_rate=5e-5,
        )
    else:
        config.update(beta=0.1, loss_type="sigmoid", learning_rate=8e-6)
    if method in PAPER_METHODS:
        config.update(
            warmup_steps=1 if pilot else 27,
            save_steps=2 if pilot else 50,
            eval_strategy="steps",
            eval_steps=2 if pilot else 100,
            generate_eval_examples=False,
            log_decoded_samples=False,
        )
    if method == "dpo-paper-ld":
        config["ld_alpha"] = 0.5
    return config


def verify_length_comparison(request, original):
    config = dict(original["config"], ld_alpha=0.5)
    for key in ("dataset", "output_dir"):
        config[key] = request["config"][key]
    if original["config"].get("ld_alpha") is not None or request != {**original, "config": config}:
        raise ValueError("the length comparison must use the original screened pilot data and recipe")


def run(method, size, commit, *, resume_pilot=True):
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415 -- training image

    transfer = method in TRANSFER_METHODS
    paper = method in PAPER_METHODS or transfer
    if method == "dpo-paper-ld" and size != "screened-pilot":
        raise ValueError("the length comparison requires the screened pilot")
    if method not in ("sft", "dpo", "dpo-base", "dpo-mage", "dpo-human", *PAPER_METHODS, *TRANSFER_METHODS) or (
        size not in ("pilot", "full") and not (size == "screened-pilot" and paper)
    ):
        raise ValueError("invalid experiment stage")
    pilot = size != "full"
    folder = ROOT / size / method
    folder.mkdir(exist_ok=True, parents=True)
    data = ROOT / "data"
    digests = (
        {} if method in PUBLISHED_METHODS or transfer else json.loads((data / "manifest.json").read_bytes())["digests"]
    )
    source = data / "sft.jsonl" if method == "sft" else ROOT / size / "pairs.jsonl"
    model = initial_model(size, method)
    if method == "sft" and file_sha256(source) != digests["sft"]:
        raise ValueError("supervised data hash mismatch")
    expected = 16 if pilot else 256
    validation = []
    if paper:
        from paper_data import load_splits  # noqa: PLC0415

        source_folder = split_folder(ROOT, size, method)
        if transfer:
            from export_vllm import verify_export  # noqa: PLC0415

            arm = method.removeprefix("dpo-transfer-")
            source_folder = ROOT / "iteration-15/splits" / arm
            manifest_path = source_folder.parent / "manifest.json"
            if file_sha256(manifest_path) != "017e443d3c779207ad0b5e11147d7e35017ab553ef25334003e84833270d419c":
                raise ValueError("unregistered transfer inputs")
            manifest = json.loads(manifest_path.read_bytes())
            parent = ROOT / "full/dpo-pedrotti/checkpoints/checkpoint-875"
            if file_sha256(parent / "adapter_model.safetensors") != manifest["parent"]:
                raise ValueError("invalid transfer parent")
            verify_export(model, parent)
            for split in ("train", "validation"):
                if file_sha256(source_folder / f"{split}.jsonl") != manifest["files"][f"{arm}/{split}.jsonl"]:
                    raise ValueError("transfer split checksum mismatch")
            rows, validation = (read_jsonl(source_folder / f"{split}.jsonl") for split in ("train", "validation"))
            digests = {r["dataset"]: r["revision"] for r in rows + validation}
        elif method in PUBLISHED_METHODS:
            rows, validation = published_splits(source_folder, method, size)
            digests = {r["dataset"]: r["revision"] for r in rows + validation}
        else:
            rows, validation = load_splits(source_folder, size)
        expected = len(rows)
    elif method == "dpo-human":
        from prose_screen import selected_folder, training_rows  # noqa: PLC0415

        preference_folder = selected_folder(ROOT / "full/human-preferences")
        rows = training_rows(preference_folder, pilot)
        expected = len(rows)
    else:
        rows = read_jsonl(source)[:expected] if method == "sft" else read_jsonl(source)
    if method not in ("sft", "dpo-human") and not paper:
        selection = json.loads((ROOT / size / "pair-selection.json").read_bytes())
        expected = selection["selected"]
        if not (8 if pilot else 64) <= expected <= (16 if pilot else 256) or expected % (4 if pilot else 8):
            raise ValueError("invalid screened preference count")
    if len(rows) != expected:
        raise ValueError("incomplete training partition")
    if method == "dpo-mage":
        from training_mage import audited_pairs  # noqa: PLC0415

        rows = audited_pairs(source, rows, pilot=pilot)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    training = []
    for row in rows + validation:
        prompt = [{"role": "user", "content": row["prompt"]}]
        chosen = [{"role": "assistant", "content": row["chosen" if paper or method == "dpo-human" else "human"]}]
        dialogs = [prompt + chosen]
        item = {"messages": dialogs[0]}
        if method != "sft":
            rejected = [{"role": "assistant", "content": row["rejected"]}]
            dialogs.append(prompt + rejected)
            if method == "dpo-mage" and row["training_mage"]["prefer_draft"]:
                chosen, rejected = rejected, chosen
            item = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        for dialog in dialogs:
            ids = tokenizer.apply_chat_template(dialog, tokenize=True, reasoning_effort="low", return_dict=False)
            if len(ids) > 3072:
                raise ValueError(f"{row['id']} needs {len(ids)} tokens")
        training.append(dict(item, effort="low"))
    dataset = folder / "train.jsonl"
    output = folder / "checkpoints"
    heldout = training[len(rows) :]
    training = training[: len(rows)]
    data_path = folder / "preference-dataset" if heldout else dataset
    config = configuration(method, pilot, model, data_path, output)
    if size == "screened-pilot":
        config.update(gradient_accumulation_steps=8, save_steps=4, eval_steps=4)
    if transfer:
        config.update(
            eval_steps=8,
            save_steps=8,
            eval_strategy="steps",
            warmup_steps=1,
            generate_eval_examples=False,
            log_decoded_samples=False,
        )
    request = {
        "config": config,
        "rows": json_digest(training),
        "base": REVISION,
        "sources": digests,
        "groups": [r["id"] for r in rows],
    }
    if method == "dpo-human":
        request["preference_folder"] = preference_folder.relative_to(ROOT).as_posix()
        request["preference_selection_sha256"] = file_sha256(preference_folder / "selection.json")
        request["preference_releases"] = {r["dataset"]: r["revision"] for r in rows}
    if heldout:
        request["validation_digest"] = json_digest(heldout)
        request["splits_sha256"] = file_sha256(manifest_path if transfer else source_folder / "splits.json")
    if method == "dpo-paper-ld":
        verify_length_comparison(request, json.loads((folder.parent / "dpo-paper/request.json").read_bytes()))
    binding = folder / "request.json"
    if binding.exists() and json.loads(binding.read_text()) != request:
        if output.exists():
            raise ValueError("training request differs from the stored run")
        # A config rejected before Halo created its output can be corrected; retain the failed request.
        binding.rename(folder / f"request-{file_sha256(binding)}.json")
    finished = folder / "trained.json"
    if heldout and finished.exists():
        result = json.loads(finished.read_bytes())
        last = output / f"checkpoint-{result['steps']}"
        if (
            result["data_sha256"] != request["rows"]
            or str(last) != result["checkpoint"]
            or file_sha256(last / "adapter_model.safetensors") != result["adapter_sha256"]
        ):
            raise ValueError("the completed adapter differs from its receipt")
        return result
    write_json(binding, request)
    write_jsonl(dataset, training)
    if heldout:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415

        write_jsonl(folder / "validation.jsonl", heldout)
        if not data_path.exists():
            with TemporaryDirectory(dir=folder) as temp:
                staged = Path(temp) / "dataset"
                DatasetDict(train=Dataset.from_list(training), test=Dataset.from_list(heldout)).save_to_disk(
                    str(staged)
                )
                staged.rename(data_path)
    script = SRC / ("scripts/training/sft.py" if method == "sft" else "scripts/training/preference/dpo.py")
    if heldout:
        script = SRC / "experiments/brief_writer/paper_trainer.py"
    total = math.ceil(len(training) / config["gradient_accumulation_steps"])
    started = time.monotonic()
    events = folder / "resume-events.json"
    resumed = json.loads(events.read_bytes()) if heldout and events.is_file() else []
    while True:
        saved = checkpoints(output)
        step = int(saved[-1].name.split("-")[-1]) if saved else 0
        if step == total:
            break
        if saved:
            config["resume_from_checkpoint"] = str(saved[-1])
            if step not in resumed:
                resumed.append(step)
            if heldout:
                write_json(events, resumed)
        path = folder / "run.yaml"
        path.write_text(yaml.safe_dump(config))
        logger.opt(lazy=True).info(
            "Launching {} from step {} of {}", lambda: method, lambda step=step: step, lambda: total
        )
        process = subprocess.Popen([sys.executable, "-u", str(script), str(path)], cwd=SRC)
        restart = False
        try:
            while process.poll() is None:
                saved = checkpoints(output)
                current = int(saved[-1].name.split("-")[-1]) if saved else 0
                write_json(
                    folder / "progress.json",
                    {
                        "stage": method,
                        "pid": process.pid,
                        "last_checkpoint": current,
                        "expected_steps": total,
                        "elapsed_s": round(time.monotonic() - started, 1),
                        "time": time.time(),
                    },
                )
                commit()
                if pilot and resume_pilot and not step and 0 < current < total and not resumed:
                    process.terminate()
                    process.wait(timeout=45)
                    restart = True
                    break
                time.sleep(3 if pilot else 12)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            commit()
        if restart:
            continue
        if process.returncode:
            raise RuntimeError(f"Halo {method} exited {process.returncode}")
        if heldout and not pilot and checkpoints(output):
            last_step = int(checkpoints(output)[-1].name.split("-")[-1])
            if step < last_step < total:
                commit()
                return {"partial": True, "step": last_step, "expected": total}
        if not checkpoints(output) or checkpoints(output)[-1].name != f"checkpoint-{total}":
            raise RuntimeError("final checkpoint missing")
    last = checkpoints(output)[-1]
    state = json.loads((last / "trainer_state.json").read_text())
    losses = [v["loss"] for v in state["log_history"] if "loss" in v]
    if state["global_step"] != total or not losses or not all(math.isfinite(x) and x > 0 for x in losses):
        raise ValueError("training ended without a finite loss history and expected optimizer step")
    if not (last / "adapter_model.safetensors").is_file() or not (last / "scheduler.pt").is_file():
        raise ValueError("final checkpoint lacks adapter or scheduler state")
    if heldout and not any(
        r.get("step") == total and math.isfinite(r.get("eval_loss", math.nan)) for r in state["log_history"]
    ):
        raise ValueError("final preference validation loss missing")
    result = {
        "checkpoint": str(last),
        "adapter_sha256": file_sha256(last / "adapter_model.safetensors"),
        "steps": total,
        "losses": losses,
        "resumed_at": resumed,
        "data_sha256": request["rows"],
        "elapsed_s": time.monotonic() - started,
    }
    write_json(folder / "trained.json", result)
    commit()
    return result
