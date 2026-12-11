"""Sample two reproducible Inkling drafts per frozen training brief in one resident vLLM engine."""

import json
import os
import time
from pathlib import Path

from journal import Journal
from loguru import logger
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl
from writer_release import BASE, REVISION


def run(folder, assets, digest, commit):
    from generate import assignment_seed, completion_fields, render_prompt  # noqa: PLC0415
    from generate_vllm import IMAGE, completion_ids  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams, __version__  # noqa: PLC0415

    info = json.loads((folder / "source.json").read_bytes())
    if file_sha256(folder / "assignments.jsonl") != digest or info["assignments_sha256"] != digest:
        raise ValueError("the uploaded prompt set differs from its frozen SHA")
    rows = read_jsonl(folder / "assignments.jsonl")
    if not 1 <= len(rows) == info["count"] <= 256 or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("unexpected writing prompt count or repeated source group")
    model = assets / "hf/hub" / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    cap = 2048
    settings = {
        "model": BASE,
        "revision": REVISION,
        "image": IMAGE,
        "vllm": __version__,
        "seeds": [17, 29],
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "max_tokens": cap,
        "script": file_sha256(Path(__file__)),
        "template": sha256_text(tokenizer.get_chat_template()),
    }
    journal = Journal(folder / "journal", commit=commit)
    engine = None

    def generate(batch):
        nonlocal engine
        if engine is None:
            started = time.monotonic()
            engine = LLM(
                model=str(model),
                max_model_len=4096,
                max_num_seqs=16,
                seed=17,
                gpu_memory_utilization=0.85,
                enable_prefix_caching=True,
                generation_config="vllm",
                limit_mm_per_prompt={"image": 0, "video": 0},
            )
            logger.opt(lazy=True).info("Initialized vanilla writer in {:.2f}s", lambda: time.monotonic() - started)
        prompts = []
        params = []
        for r in batch:
            ids = render_prompt(tokenizer, r, return_dict=False)
            if len(ids) + cap > 4096:
                raise ValueError("a training brief exceeds the inference window")
            for seed in settings["seeds"]:
                prompts.append({"prompt_token_ids": ids})
                params.append(
                    SamplingParams(
                        temperature=0.7,
                        top_p=0.8,
                        top_k=20,
                        seed=assignment_seed(seed, r["id"]),
                        max_tokens=cap,
                        stop_token_ids=[tokenizer.eos_token_id],
                        detokenize=False,
                    )
                )
        started = time.monotonic()
        outputs = engine.generate(prompts, params, use_tqdm=False)
        answers = []
        for q, o in zip(prompts, outputs, strict=True):
            if q["prompt_token_ids"] != o.prompt_token_ids or not o.finished or len(o.outputs) != 1:
                raise ValueError("vLLM changed a paired assignment")
            ids = completion_ids(o.outputs[0], tokenizer.eos_token_id, cap)
            answers.append(completion_fields(tokenizer, ids, cap, len(q["prompt_token_ids"])))
        return {
            "rows": [
                {
                    "id": r["id"],
                    "prompt_sha256": sha256_text(r["prompt"]),
                    "writer_revision": REVISION,
                    "answers": [
                        dict(a, seed=s, item_seed=assignment_seed(s, r["id"]))
                        for a, s in zip((first, second), (17, 29), strict=True)
                    ],
                }
                for r, first, second in zip(batch, answers[::2], answers[1::2], strict=True)
            ],
            "generation_seconds": time.monotonic() - started,
        }

    saved = []
    times = []
    for offset in range(0, len(rows), 16):
        batch = rows[offset : offset + 16]
        key = {"assignments": digest, "offset": offset, "settings": json_digest(settings)}
        result = journal.compute("pairs", key, lambda batch=batch: generate(batch))
        saved.extend(result["rows"])
        times.append(result["generation_seconds"])
        logger.opt(lazy=True).info(
            "Saved paired vanilla drafts for {} of {} briefs; batch {:.2f}s",
            lambda: len(saved),
            lambda: len(rows),
            lambda: times[-1],
        )
    write_jsonl(folder / "draws.jsonl", saved)
    receipt = {
        "assignments_sha256": digest,
        "draws_sha256": file_sha256(folder / "draws.jsonl"),
        "settings": settings,
        "count": len(saved),
        "batch_seconds": times,
    }
    write_json(folder / "draws-receipt.json", receipt)
    commit()
    return receipt
