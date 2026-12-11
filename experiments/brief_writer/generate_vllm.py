"""Generate native Inkling benchmark answers in resumable offline vLLM batches."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import torch
from budget import CENT, rate
from generate import (
    BASE,
    DEFAULT_MAX_NEW_TOKENS,
    REASONING_EFFORT,
    REVISION,
    answer_record,
    assignment_seed,
    completion_fields,
    render_prompt,
    validate_prompts,
)
from ifeval import assignments as ifeval_assignments
from journal import Journal, host_lock
from loguru import logger
from records import file_sha256, json_digest, matched_answers, sha256_text, write_json, write_jsonl
from splits import read_final, read_split
from transformers import PreTrainedTokenizerFast

IMAGE = "vllm/vllm-openai@sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7"
CHUNK_SIZE = 32


def compute_cost(seconds):
    return seconds * rate("gpu") / (100 * CENT)


def log_phase(name, seconds):
    logger.opt(lazy=True).info(
        "{phase} completed in {seconds:.3f}s (estimated compute ${cost:.5f})",
        phase=lambda: name,
        seconds=lambda: seconds,
        cost=lambda: compute_cost(seconds),
    )


def log_batch(timing):
    logger.opt(lazy=True).info(
        "Batch {batch} {state} in {seconds:.3f}s, {tokens} output tokens, {stops}, estimated compute ${cost:.5f}",
        batch=lambda: timing["batch"],
        state=lambda: "reused" if timing["cached"] else "generated",
        seconds=lambda: timing["seconds"],
        tokens=lambda: timing["output_tokens"],
        stops=lambda: timing["stop_reasons"],
        cost=lambda: timing["estimated_compute_usd"],
    )


def pilot_prompts(prompts, batch_size):
    """Select two deterministic full batches, alternating available sources."""
    sources = {}
    for row in prompts:
        sources.setdefault(row["dataset"], []).append(row)
    rows = [row for round_rows in zip_longest(*sources.values()) for row in round_rows if row is not None]
    if len(rows) < 2 * batch_size:
        raise ValueError(f"the pilot needs {2 * batch_size} frozen smoke assignments")
    return rows[: 2 * batch_size]


def completion_ids(completion, eos, budget):
    ids = list(completion.token_ids)
    if completion.finish_reason == "length" and len(ids) == budget:
        return ids
    if completion.finish_reason == "stop" and ids and len(ids) <= budget and ids[-1] == eos:
        return ids
    # Some engine builds omit the EOS ID from the returned completion.
    if completion.finish_reason == "stop" and completion.stop_reason in (None, eos) and len(ids) < budget:
        return [*ids, eos]
    raise ValueError(f"unexpected vLLM stop: {completion.finish_reason}, {completion.stop_reason}, {len(ids)} tokens")


def run_chunks(prompts, seed, settings, out, generate, commit=None):
    """Persist entire chunks so resumes preserve the original engine schedule."""
    journal = Journal(out / "chunks")
    run_key = {"assignments": json_digest(prompts), "settings": json_digest(settings), "seed": seed}
    request = out / "writer-request.json"
    if request.exists() and json.loads(request.read_bytes()) != run_key:
        outputs = ("writer-progress.json", "writer-metrics.json", "answers.jsonl")
        if any(journal.root.glob("*/*.json")) or any((out / name).exists() for name in outputs):
            raise ValueError("writer request differs; use a new output directory")
    write_json(request, run_key)
    stats = {
        "assigned": len(prompts),
        "completed": 0,
        "generated_tokens": 0,
        "generation_seconds": 0.0,
        "computed_chunks": 0,
        "cached_chunks": 0,
        "journal_seconds": 0.0,
        "load_seconds": 0.0,
        "warmup_seconds": 0.0,
        "batches": [],
    }
    answers = []
    chunk_size = settings.get("chunk_size", CHUNK_SIZE)
    for offset in range(0, len(prompts), chunk_size):
        batch = offset // chunk_size + 1
        chunk = prompts[offset : offset + chunk_size]
        key = {**run_key, "offset": offset}
        started = time.monotonic()
        previous_computed = journal.computed["writer_chunk"]

        def compute_chunk(chunk=chunk, batch=batch):
            logger.opt(lazy=True).info(
                "Batch {batch} started with {count} prompts", batch=lambda: batch, count=lambda: len(chunk)
            )
            return generate(chunk)

        result = journal.compute("writer_chunk", key, compute_chunk)
        rows = matched_answers(chunk, result["answers"], seed)
        if rows[0]["settings"] != settings:
            raise ValueError("chunk has different writer settings")
        answers.extend(rows)
        stats.update(
            completed=len(answers),
            generated_tokens=stats["generated_tokens"] + result["generated_tokens"],
            generation_seconds=stats["generation_seconds"] + result["generation_seconds"],
            load_seconds=stats["load_seconds"] + result.get("load_seconds", 0),
            warmup_seconds=stats["warmup_seconds"] + result.get("warmup_seconds", 0),
            computed_chunks=journal.computed["writer_chunk"],
            cached_chunks=journal.reused["writer_chunk"],
        )
        stats["complete_answers"] = sum(row["status"] == "ok" for row in answers)
        stats["truncated_answers"] = sum(row["stop_reason"] == "token_limit" for row in answers)
        compute_seconds = result["compute_seconds"] if stats["computed_chunks"] > previous_computed else 0
        stats["journal_seconds"] += max(0, time.monotonic() - started - compute_seconds)
        batch_seconds = result["generation_seconds"]
        timing = {
            "batch": batch,
            "prompts": len(rows),
            "seconds": batch_seconds,
            "output_tokens": result["generated_tokens"],
            "output_tokens_per_second": result["generated_tokens"] / max(batch_seconds, 1e-9),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in rows)),
            "estimated_compute_usd": compute_cost(batch_seconds),
            "cached": stats["computed_chunks"] == previous_computed,
        }
        stats["batches"].append(timing)
        log_batch(timing)
        write_json(out / "writer-progress.json", stats)
        if commit:
            commit_started = time.monotonic()
            commit()
            commit_seconds = time.monotonic() - commit_started
            stats["journal_seconds"] += commit_seconds
            log_phase(f"Batch {batch} Volume commit", commit_seconds)
    write_jsonl(out / "answers.jsonl", matched_answers(prompts, answers, seed))
    return stats


def main(argv=None, *, commit=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="frozen writing data or IFEval source cache")
    parser.add_argument("--suite", choices=["smoke", "development", "holdout", "final", "ifeval"], required=True)
    parser.add_argument("--source", choices=["all", "writingbench", "beemo", "raid", "tellmeastory"], default="all")
    parser.add_argument("--english-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-num-seqs", type=int, choices=[1, 8, 16], default=8)
    parser.add_argument("--pilot-batch-size", type=int, help="generate exactly two full smoke batches")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--base-path", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--image-digest", choices=[IMAGE], default=IMAGE)
    args = parser.parse_args(argv)
    ifeval = args.suite == "ifeval"
    if not 0 <= args.seed < 2**32 or args.max_new_tokens < 1:
        parser.error("require an unsigned 32-bit seed and a positive generation budget")
    if ifeval and args.source != "all":
        parser.error("IFEval requires all 541 official inputs")
    if args.english_only and args.suite != "holdout":
        parser.error("--english-only requires holdout")
    if args.pilot_batch_size is not None and (
        args.suite != "smoke" or args.source != "all" or args.pilot_batch_size != args.max_num_seqs
    ):
        parser.error("pilot requires the full smoke source and --pilot-batch-size equal to --max-num-seqs")
    started = time.monotonic()
    logger.info("Reading frozen assignments")
    if ifeval:
        prompts = ifeval_assignments(args.data, local_files_only=True)
    elif args.suite == "final":
        prompts = read_final(args.data)
    else:
        manifest = json.loads((args.data / "manifest.json").read_bytes())
        prompts = read_split(args.data, args.suite, manifest, args.source)
    if args.english_only:
        prompts = [row for row in prompts if row["language"] == "en"]
    if args.pilot_batch_size is not None:
        prompts = pilot_prompts(prompts, args.pilot_batch_size)
    validate_prompts(prompts)
    if not prompts or len({row["group_id"] for row in prompts}) != len(prompts):
        raise ValueError("expected one assignment per independent source group")

    split_seconds = time.monotonic() - started
    log_phase("Frozen assignments", split_seconds)
    import_started = time.monotonic()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams, __version__  # noqa: PLC0415 -- installed in the serving image

    import_seconds = time.monotonic() - import_started
    log_phase("vLLM import", import_seconds)
    tokenizer_started = time.monotonic()
    base_path = args.base_path or args.model_path
    if base_path.name != REVISION or not base_path.is_dir():
        raise ValueError("use the pinned Mini snapshot directory")
    if args.adapter is not None:
        from export_vllm import verify_export  # noqa: PLC0415 -- candidate only

        receipt = verify_export(args.model_path, args.adapter)
        adapter = receipt["adapter"]
        revision = "sha256:" + json_digest(receipt["files"])
    else:
        if args.model_path.resolve() != base_path.resolve():
            raise ValueError("a merged checkpoint requires the original adapter and base snapshot")
        adapter = None
        revision = REVISION
    config = json.loads((args.model_path / "config.json").read_bytes())
    if config.get("model_type") != "inkling2_loop":
        raise ValueError(f"expected inkling2_loop, got {config.get('model_type')}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model_path, local_files_only=True)
    tokens = {row["id"]: render_prompt(tokenizer, row, return_dict=False) for row in prompts}
    max_len = max(map(len, tokens.values())) + args.max_new_tokens
    model_limit = config["text_config"]["model_max_length"]
    if max_len > min(tokenizer.model_max_length, model_limit):
        raise ValueError("assignment plus generation budget exceeds Mini context window")
    decoding = {"temperature": 0.0} if ifeval else {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    sampling = {
        "do_sample": not ifeval,
        **decoding,
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id != config.get("eos_token_id"):
        raise ValueError("pinned model and tokenizer must agree on EOS")
    engine_options = {
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.85,
        "max_num_seqs": args.max_num_seqs,
        "max_model_len": max_len,
        "enable_prefix_caching": False,
        "generation_config": "vllm",
        "limit_mm_per_prompt": {"image": 0, "video": 0},
    }
    settings = {
        "model": BASE,
        "revision": revision,
        "adapter": adapter,
        "base_revision": REVISION,
        "tokenizer_revision": REVISION,
        "template_sha256": sha256_text(tokenizer.get_chat_template()),
        "reasoning_effort": REASONING_EFFORT,
        "sampling": sampling,
        "engine": "vllm",
        "engine_version": __version__,
        "engine_image": args.image_digest,
        "engine_options": engine_options,
        "chunk_size": args.pilot_batch_size or CHUNK_SIZE,
        "scheduling": "offline-in-process",
        "attention": "native",
        "dtype": "release-nvfp4-mxfp8",
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "generator_sha256": json_digest(
            [file_sha256(Path(__file__)), file_sha256(Path(__file__).with_name("generate.py"))]
        ),
    }
    tokenizer_seconds = time.monotonic() - tokenizer_started
    log_phase("Tokenizer and configuration", tokenizer_seconds)
    engine = None

    def params(seed, cap):
        return SamplingParams(
            seed=seed,
            max_tokens=cap,
            detokenize=False,
            stop_token_ids=[tokenizer.eos_token_id],
            **decoding,
        )

    def generate(chunk):
        nonlocal engine
        load_seconds = warmup_seconds = 0.0
        compute_started = time.monotonic()
        if engine is None:
            logger.info("Loading the vLLM model and initializing GPU kernels")
            load_started = time.monotonic()
            engine = LLM(model=str(args.model_path), seed=args.seed, **engine_options)
            load_seconds = time.monotonic() - load_started
            log_phase("Model and engine initialization", load_seconds)
            logger.info("Starting warmup")
            warm_started = time.monotonic()
            warm_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else next(iter(tokens.values()))[0]
            engine.generate(
                [{"prompt_token_ids": [warm_id]}] * args.max_num_seqs, params(args.seed, 8), use_tqdm=False
            )
            warmup_seconds = time.monotonic() - warm_started
            log_phase("Warmup", warmup_seconds)
        inputs = [tokens[row["id"]] for row in chunk]
        decode_started = time.monotonic()
        outputs = engine.generate(
            [{"prompt_token_ids": ids} for ids in inputs],
            [params(assignment_seed(args.seed, row["id"]), args.max_new_tokens) for row in chunk],
            use_tqdm=False,
        )
        seconds = time.monotonic() - decode_started
        if len(outputs) != len(chunk):
            raise ValueError("vLLM returned the wrong number of requests")
        answers = []
        for row, expected, output in zip(chunk, inputs, outputs, strict=True):
            if output.prompt_token_ids != expected or len(output.outputs) != 1 or not output.finished:
                raise ValueError(f"{row['id']}: vLLM output did not match submitted prompt")
            ids = completion_ids(output.outputs[0], tokenizer.eos_token_id, args.max_new_tokens)
            fields = completion_fields(tokenizer, ids, args.max_new_tokens, len(expected))
            answers.append(answer_record(row, args.seed, settings, fields, seconds / len(chunk)))
        return {
            "answers": answers,
            "generation_seconds": seconds,
            "generated_tokens": sum(len(a["output_token_ids"]) for a in answers),
            "compute_seconds": time.monotonic() - compute_started,
            "load_seconds": load_seconds,
            "warmup_seconds": warmup_seconds,
        }

    with host_lock(args.out, blocking=False):
        args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        stats = run_chunks(prompts, args.seed, settings, args.out, generate, commit)
        stats.update(
            answers_sha256=file_sha256(args.out / "answers.jsonl"),
            split_seconds=split_seconds,
            import_seconds=import_seconds,
            tokenizer_seconds=tokenizer_seconds,
            wall_seconds=max(
                time.monotonic() - started,
                sum(stats[key] for key in ("load_seconds", "warmup_seconds", "generation_seconds", "journal_seconds")),
            ),
            tokens_per_second=stats["generated_tokens"] / max(stats["generation_seconds"], 1e-9),
        )
        stats["complete_answers_per_hour"] = 3600 * stats["complete_answers"] / max(stats["generation_seconds"], 1e-9)
        stats["estimated_compute_usd"] = compute_cost(stats["wall_seconds"])
        write_json(args.out / "writer-metrics.json", stats)
        if commit:
            commit()
    log_phase("Writer total", stats["wall_seconds"])
    sys.stdout.write(json.dumps(stats) + "\n")
    return stats


if __name__ == "__main__":
    main()
