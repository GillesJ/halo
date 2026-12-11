"""Generate writing-eval answers once and score their visible text for quality and AI detection."""

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from critic import CRITIC, REVISION, TEMPLATE, load_critic
from detectors import DETECTOR_REVISIONS, OPERATING_POINTS, load_detector, require_mage_cleaner
from generate import BASE, DEFAULT_MAX_NEW_TOKENS, generate_saved, resolve_model_revision
from journal import Journal, host_lock
from prepare import prepare
from quality import reader_packet, reader_protocol
from records import file_sha256, index_by_id, json_digest, matched_answers, read_jsonl, sha256_text, write_jsonl
from report import supports_detection, write_report
from run_state import open_run, phase, seal_run, verify_complete
from splits import PROTOCOL, read_final, read_split

HERE = Path(__file__).resolve().parent


def published_responses(prompts, path, model, revision, seed):
    """Import the benchmark's native index/response format using participant-declared run metadata."""
    source = {}
    for entry in read_jsonl(path):
        index = entry.get("index")
        if type(index) not in (str, int) or str(index) in source or not isinstance(entry.get("response"), str):
            raise ValueError("expected unique WritingBench index and final response string")
        source[str(index)] = entry["response"]
    settings = {
        "model": model,
        "revision": revision,
        "format": "WritingBench index/response",
        "source_file_sha256": file_sha256(path),
    }
    saved = []
    for row in prompts:
        if row["dataset"] != "writingbench" or row["source_id"] not in source:
            raise ValueError(f"missing WritingBench assignment {row['id']}")
        raw = source[row["source_id"]]
        # WritingBench's process_gen_field removes a separate reasoning preamble.
        _, marker, visible = raw.partition("</think>\n\n")
        text = visible if marker else raw
        status = "ok" if text.strip() else "empty"
        if text.lstrip().startswith(("<think>", "<|message_model|>", "<|content_thinking|>")):
            text, status = "", "unparsed_channels"
        saved.append(
            {
                **row,
                "text": text,
                "seed": seed,
                "settings": settings,
                "status": status,
                "prompt_sha256": sha256_text(row["prompt"]),
                "text_sha256": sha256_text(text),
            }
        )
    return saved


def scorer_spec(names, device):
    return {
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "tokenizers": version("tokenizers"),
        "code_sha256": file_sha256(HERE / "detectors.py"),
        "detectors": {
            n: {
                "revisions": DETECTOR_REVISIONS[n],
                "threshold": OPERATING_POINTS[n][0],
                "comparison": OPERATING_POINTS[n][1],
            }
            for n in names
        },
    }


def reuse_controls(path, controls, spec):
    prior = json.loads((path / "report.json").read_bytes())
    cached = path / "control-scores.jsonl"
    if prior["run"]["scoring"] != spec or file_sha256(cached) != prior["sha256"]["control-scores.jsonl"]:
        raise ValueError("cached human scores have different scorer settings or digest")
    by_id = index_by_id(read_jsonl(cached))
    if by_id.keys() != index_by_id(controls).keys():
        raise ValueError("cached human assignments differ")
    for row in controls:
        prior_row = by_id[row["id"]]
        if any(prior_row.get(k) != v for k, v in row.items()):
            raise ValueError(f"cached human passage or provenance differs at {row['id']}")
        row["detectors"] = prior_row["detectors"]


def describe_workload(answers, controls, names, quality):
    eligible = [row for row in answers if row["status"] == "ok" and "rubric" in row]
    return {
        "assigned": len(answers),
        "datasets": dict(Counter(row["dataset"] for row in answers)),
        "generation_status": dict(Counter(row["status"] for row in answers)),
        "detectors": list(names),
        "full_answers_per_detector": sum(supports_detection(row) and row["status"] == "ok" for row in answers),
        "partial_answers_per_detector": sum(
            supports_detection(row) and row["status"] == "token_limit" and bool(row["text"].strip()) for row in answers
        ),
        "controls_per_detector": len(controls),
        "quality": quality,
        "quality_eligible": len(eligible),
        "critic_criteria": sum(len(row["rubric"]) for row in eligible) if quality == "critic" else 0,
    }


def score_answers(
    answers, controls, names, device, cached=False, loader=load_detector, *, journal=None, spec=None, on_load=None
):
    for row in answers:
        row["detectors"] = {}
        row["word_count"] = len(row["text"].split())
    if not cached:
        for control in controls:
            control["detectors"] = {}

    def detect(text):
        nonlocal scorer
        if scorer is None:
            start = time.monotonic()
            scorer = loader(name, device)
            if on_load is not None:
                on_load(time.monotonic() - start)
        return scorer(text)

    def reading(row, control):
        if control:
            return detect(row["text"])
        if not supports_detection(row):
            return {"status": "unsupported_language", "tokens": 0, "score": None, "prefix_score": None}
        if row["status"] == "ok":
            return detect(row["text"])
        if row["status"] == "token_limit" and row["text"].strip():
            value = detect(row["text"])
            return {
                "status": "generation_token_limit",
                "tokens": value["tokens"],
                "score": None,
                "prefix_score": None,
                "partial_detector_status": value["status"],
                "partial_generation_score": value["score"]
                if value["score"] is not None
                else value.get("prefix_score"),
            }
        return {"status": "generation_" + row["status"], "tokens": 0, "score": None, "prefix_score": None}

    for name in names:
        scorer = None
        for is_control, rows in ((False, answers), (True, [] if cached else controls)):
            for row in rows:
                if journal is None:
                    result = reading(row, is_control)
                else:
                    key = {
                        "id": row["id"],
                        "name": name,
                        "control": is_control,
                        "text_sha256": sha256_text(row["text"]),
                        "status": row.get("status"),
                        "language": row.get("language", "en"),
                        "protocol": spec,
                    }
                    result = journal.compute("detector", key, partial(reading, row, is_control))
                row["detectors"][name] = result
        scorer = None
        gc.collect()


def main(argv=None, *, commit=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="frozen prompt directory, prepared if absent")
    parser.add_argument("--suite", choices=["smoke", "development", "holdout", "final"], default="smoke")
    parser.add_argument("--source", choices=["all", "writingbench", "beemo", "raid", "tellmeastory"], default="all")
    parser.add_argument(
        "--english-only", action="store_true", help="use only the English slice of the final writing set"
    )
    parser.add_argument("--out", type=Path, help="new run directory outside the checkout")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--model", help="writer Hub ID or local merged Mini checkpoint")
    parser.add_argument("--revision", help="writer Hub commit, or declared revision for imported responses")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--resume", action="store_true", help="verify this run and resume missing work")
    parser.add_argument("--reuse-from", type=Path, help="copy matching saved items from an earlier run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answers", type=Path, help="rescore the saved answers.jsonl without loading the writer")
    parser.add_argument(
        "--check-answers",
        action="store_true",
        help="validate saved answers and report workload without model inference",
    )
    mode.add_argument(
        "--writingbench-responses", type=Path, help="publisher-format index/response JSONL with final answers"
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda", help="scoring device (writer requires CUDA)"
    )
    parser.add_argument(
        "--quality", choices=["critic", "reader"], default="critic", help="critic scores now or blind ballots"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/halo-writing-eval", help="pinned datasets and rubric cache"
    )
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument(
        "--calibrate", action="store_true", help="also score disjoint RAID/Beemo control passages"
    )
    calibration.add_argument("--controls-from", type=Path, help="reuse verified human scores from a matching run")
    args = parser.parse_args(argv)
    if args.check_answers:
        if not args.answers or args.out or args.resume or args.reuse_from:
            parser.error("--check-answers requires --answers and takes no output or resume options")
        if not args.data.is_dir():
            parser.error("--check-answers requires an existing frozen prompt directory")
    elif not args.out:
        parser.error("--out is required for a scoring run")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    if args.writingbench_responses and (args.source != "writingbench" or not args.model or not args.revision):
        parser.error("published responses require --source writingbench, --model and --revision")
    if args.answers and (args.model or args.revision):
        parser.error("native saved answers already contain model and revision")
    if (args.writingbench_responses or args.answers) and (args.adapter or args.max_new_tokens is not None):
        parser.error("saved answers already fix the adapter and generation length")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.source == "writingbench" and args.suite != "holdout":
        parser.error("WritingBench is reserved for --suite holdout; use tellmeastory, beemo or raid for development")
    if args.suite == "holdout" and args.source in ("raid", "tellmeastory"):
        parser.error(f"{args.source} supplies development prompts only")
    if args.english_only and args.suite != "holdout":
        parser.error("--english-only selects the English slice of --suite holdout")
    if args.source == "writingbench" and (args.calibrate or args.controls_from):
        parser.error("WritingBench has no matched human calibration or audit passages")
    if args.suite != "holdout" and (args.calibrate or args.controls_from):
        parser.error("the prepared human control pools are reserved for the locked holdout")
    # The final panel's ConPara and Binoculars readings come from the full-document scorer, not this run.
    names = {"holdout": ("conpara", "binoculars"), "final": ()}.get(args.suite, ("mage",))
    if not args.data.exists():
        prepare(args.cache, args.data)
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    prompts = (
        read_final(args.data) if args.suite == "final" else read_split(args.data, args.suite, manifest, args.source)
    )
    if args.english_only:
        prompts = [row for row in prompts if row["language"] == "en"]
    index_by_id(prompts)
    if not prompts or len({r["group_id"] for r in prompts}) != len(prompts):
        raise ValueError("expected one assignment per independent source group")
    controls = []
    if args.calibrate or args.controls_from:
        datasets = {r["dataset"] for r in prompts}
        controls = [r for r in read_split(args.data, "controls", manifest, args.source) if r["dataset"] in datasets]
        groups = [r["group_id"] for r in prompts + controls]
        if len(set(groups)) != len(groups):
            raise ValueError("human calibration, audit and writing groups must be disjoint")
    if args.reuse_from and not (args.reuse_from / "journal").is_dir():
        parser.error("--reuse-from requires an evaluation run with a journal")
    if args.reuse_from and args.reuse_from.resolve() == args.out.resolve():
        parser.error("use --resume for the same output directory")

    input_answers = args.writingbench_responses or args.answers
    writer_model = args.model or BASE
    imported = None
    if input_answers:
        imported = (
            read_jsonl(args.answers)
            if args.answers
            else published_responses(prompts, input_answers, args.model, args.revision, args.seed)
        )
    if "mage" in names:
        require_mage_cleaner()
    if args.check_answers:
        answers = matched_answers(prompts, imported, args.seed)
        workload = describe_workload(answers, [] if args.controls_from else controls, names, args.quality)
        sys.stdout.write(json.dumps(workload, sort_keys=True) + "\n")
        return

    # The in-process writer and imported answers must leave scoring in the same numerical environment.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    spec = scorer_spec(names, args.device)
    spec.update(
        {
            "cuda": torch.version.cuda,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "evaluation_code_sha256": file_sha256(Path(__file__)),
        }
    )
    critic_protocol = (
        {
            "method": "critic",
            "model": CRITIC,
            "revision": REVISION,
            "template_sha256": TEMPLATE["sha256"],
            "code_sha256": file_sha256(HERE / "critic.py"),
            "runtime": {k: v for k, v in spec.items() if k not in ("detectors", "code_sha256")},
        }
        if args.quality == "critic"
        else reader_protocol()
    )
    if imported is not None:
        writer = {"settings": imported[0].get("settings"), "import_sha256": file_sha256(input_answers)}
    else:
        writer = {
            "model": writer_model,
            "revision": resolve_model_revision(writer_model, args.revision),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "max_new_tokens": args.max_new_tokens or DEFAULT_MAX_NEW_TOKENS,
            "generator_sha256": file_sha256(HERE / "generate.py"),
            "adapter": {f: file_sha256(args.adapter / f) for f in ("adapter_config.json", "adapter_model.safetensors")}
            if args.adapter
            else None,
        }
    request = {
        "protocol": PROTOCOL,
        "suite": args.suite,
        "source": args.source,
        "seed": args.seed,
        "writer": writer,
        "import_format": "writingbench" if args.writingbench_responses else "native",
        "manifest_sha256": file_sha256(manifest_path),
        "assignments_sha256": json_digest(prompts),
        "detectors": list(names),
        "scoring": spec,
        "quality": args.quality,
        "quality_protocol": critic_protocol,
        "control_ids": [r["id"] for r in controls],
        "imported_controls": file_sha256(args.controls_from / "report.json") if args.controls_from else None,
    }
    if args.controls_from:
        reuse_controls(args.controls_from, controls, spec)
    with host_lock(args.out, blocking=False):
        journal = Journal(
            args.out / "journal", commit=commit, reuse=args.reuse_from / "journal" if args.reuse_from else None
        )
        complete = args.resume and verify_complete(args.out, journal)
        nonce = open_run(args.out, request, prompts, args.resume, commit)
        if not complete:
            evaluate(args, request, prompts, controls, journal, nonce, commit, imported)
    sys.stdout.write(str(args.out / "report.md") + "\n")


def evaluate(args, request, prompts, controls, journal, nonce, commit, imported):
    answer_path = args.out / "answers.jsonl"
    timed = partial(phase, args.out, commit=commit, journal=journal)
    device = torch.cuda if args.device == "cuda" else None
    with timed("writer", cuda=torch.cuda if imported is None and torch.cuda.is_available() else None) as loaded:
        saved = imported
        if saved is None:
            saved = generate_saved(
                prompts,
                seed=args.seed,
                model=args.model,
                revision=args.revision,
                adapter=args.adapter,
                max_new_tokens=args.max_new_tokens,
                journal=journal,
                on_load=loaded,
            )
        answers = matched_answers(prompts, saved, args.seed)
        write_jsonl(answer_path, answers)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    instances = [
        {
            **{k: v for k, v in a.items() if k not in ("output_token_ids", "settings")},
            "model": a["settings"]["model"],
            "model_revision": a["settings"]["revision"],
            "adapter": a["settings"].get("adapter"),
        }
        for a in answers
    ]
    packet = reader_packet(instances, pending=f"awaiting_{args.quality}", ballot_nonce=nonce)
    if packet:
        write_jsonl(args.out / "ballots.jsonl", packet)
    spec = request["scoring"]
    with timed("detector", cuda=device) as loaded:
        score_answers(
            instances,
            controls,
            request["detectors"],
            args.device,
            cached=bool(args.controls_from),
            journal=journal,
            spec=json_digest(spec),
            on_load=loaded,
        )
    run = {
        "protocol": PROTOCOL,
        "suite": args.suite,
        "source": args.source,
        "seed": args.seed,
        "settings": answers[0]["settings"],
        "manifest_sha256": request["manifest_sha256"],
        "prompts_sha256": file_sha256(args.out / "prompts.jsonl"),
        "answers_sha256": file_sha256(answer_path),
        "detectors": spec["detectors"],
        "scoring": spec,
        "quality_rater": f"{CRITIC}@{REVISION}" if args.quality == "critic" else "blind reader",
        "quality_protocol": request["quality_protocol"],
    }
    if all(isinstance(a.get("output_token_ids"), list) for a in answers):
        run["output_tokens"] = sum(len(a["output_token_ids"]) for a in answers)
    if all(type(a.get("reasoning_tokens")) is int for a in answers):
        run["reasoning_tokens"] = sum(a["reasoning_tokens"] for a in answers)
    if args.quality == "critic" and packet:
        with timed("critic", cuda=device) as loaded:
            critic = load_critic(
                args.device, args.cache, journal=journal, protocol=json_digest(run["quality_protocol"]), on_load=loaded
            )
            for row in instances:
                if "rating_id" in row:
                    row["quality"] = critic(row)
    write_report(args.out, instances, controls, run)
    seal_run(args.out, journal, commit)


if __name__ == "__main__":
    main()
