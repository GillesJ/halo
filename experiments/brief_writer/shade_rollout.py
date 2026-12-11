"""Training draws with their sampling log-probabilities and probe answers from one merged Inkling snapshot."""

import hashlib
import json
import os
import time
from pathlib import Path

from generate import REASONING_EFFORT, assignment_seed, completion_fields, render_prompt
from generate_vllm import IMAGE, completion_ids
from journal import Journal
from loguru import logger
from records import file_sha256, json_digest, sha256_text
from shade_schedule import SEED
from writer_release import BASE, REVISION

TRAINING = {"temperature": 0.8, "top_p": 0.9, "top_k": -1, "max_tokens": 2048}
EVALUATION = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 4096}
ENGINE = {
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.85,
    "max_num_seqs": 16,
    "enable_prefix_caching": False,
    "generation_config": "vllm",
    "limit_mm_per_prompt": {"image": 0, "video": 0},
}


def draw_seed(seed, group_id, update, draw):
    digest = hashlib.sha256(json.dumps([seed, group_id, update, draw]).encode()).hexdigest()
    return int(digest[:16], 16) % 2**63


def requests(briefs, probes, update, draws):
    """Every generation of one rollout call: ``draws`` per training brief, then one per probe."""
    out = [
        {
            "kind": "draw",
            "id": brief["id"],
            "group_id": brief["group_id"],
            "update": update,
            "draw": d,
            "seed": draw_seed(SEED, brief["group_id"], update, d),
        }
        for brief in briefs
        for d in range(draws)
    ]
    out += [
        {"kind": "probe", "id": p["id"], "group_id": p["group_id"], "seed": assignment_seed(SEED, p["id"])}
        for p in probes
    ]
    return out


def sampled_logprobs(completion, ids):
    """The sampled token's log-probability at each position, aligned with ``ids``."""
    if completion.logprobs is None or len(completion.logprobs) != len(ids):
        raise ValueError("vLLM returned no log-probability for some sampled token")
    return [float(step[token].logprob) for step, token in zip(completion.logprobs, ids, strict=True)]


def run(snapshot, identity, briefs, probes, update, draws, out, commit, training=TRAINING):
    """Generate one rollout call into ``out`` (journaled); ``identity`` is the snapshot's verified export receipt and
    ``training`` the draws' decoding."""
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams, __version__  # noqa: PLC0415 -- installed in the serving image

    tokenizer = PreTrainedTokenizerFast.from_pretrained(snapshot, local_files_only=True)
    rows = {r["id"]: r for r in [*briefs, *probes]}
    planned = requests(briefs, probes, update, draws)
    prompts = {i: render_prompt(tokenizer, r, return_dict=False) for i, r in rows.items()}
    settings = {
        "model": BASE,
        "base_revision": REVISION,
        "snapshot": identity,
        "template_sha256": sha256_text(tokenizer.get_chat_template()),
        "reasoning_effort": REASONING_EFFORT,
        "training": training,
        "evaluation": EVALUATION,
        "engine": ENGINE,
        "engine_image": IMAGE,
        "engine_version": __version__,
        "source": json_digest([file_sha256(Path(__file__)), file_sha256(Path(__file__).with_name("generate.py"))]),
    }
    key = {"requests": json_digest(planned), "prompts": json_digest(prompts), "settings": json_digest(settings)}

    def generate():
        started = time.monotonic()
        engine = LLM(
            model=str(snapshot),
            seed=SEED,
            max_model_len=max(map(len, prompts.values())) + EVALUATION["max_tokens"],
            **ENGINE,
        )
        load_seconds = time.monotonic() - started
        eos = tokenizer.eos_token_id
        params = []
        for r in planned:
            decoding = training if r["kind"] == "draw" else EVALUATION
            params.append(
                SamplingParams(
                    **decoding,
                    seed=r["seed"],
                    stop_token_ids=[eos],
                    detokenize=False,
                    logprobs=0 if r["kind"] == "draw" else None,
                )
            )
        started = time.monotonic()
        outputs = engine.generate([{"prompt_token_ids": prompts[r["id"]]} for r in planned], params, use_tqdm=False)
        seconds = time.monotonic() - started
        records = []
        for r, o, p in zip(planned, outputs, params, strict=True):
            if o.prompt_token_ids != prompts[r["id"]] or not o.finished or len(o.outputs) != 1:
                raise ValueError(f"{r['id']}: vLLM output does not match its request")
            ids = completion_ids(o.outputs[0], eos, p.max_tokens)
            record = {**r, **completion_fields(tokenizer, ids, p.max_tokens, len(o.prompt_token_ids))}
            record["visible_words"] = len(record["text"].split())
            record["prompt_token_ids"] = o.prompt_token_ids
            if r["kind"] == "draw":
                record["behavior_logps"] = sampled_logprobs(o.outputs[0], ids)
            records.append(record)
        return {
            "records": records,
            "load_seconds": load_seconds,
            "generation_seconds": seconds,
            "generated_tokens": sum(len(x["output_token_ids"]) for x in records),
        }

    result = Journal(out / "journal", commit=commit).compute("rollout", key, generate)
    logger.opt(lazy=True).info(
        "Rollout {} for update {}: {} tokens in {:.1f}s after a {:.1f}s load",
        lambda: key["requests"][:12],
        lambda: update,
        lambda: result["generated_tokens"],
        lambda: result["generation_seconds"],
        lambda: result["load_seconds"],
    )
    return {"key": key, "settings": settings, **result}


def write_batch(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return file_sha256(path)
