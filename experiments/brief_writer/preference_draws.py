"""Generate one supervised-writer alternative per training brief and screen pair quality."""

import json
import os
from collections import Counter
from pathlib import Path

from journal import Journal
from loguru import logger
from records import file_sha256, json_digest, read_jsonl, write_json, write_jsonl

ROOT = Path("/mnt/results/training-v1")
ASSETS = Path("/mnt/assets")
CAP = 1536
EXTRA_SHA256 = "813411a31eb734b160efbbc5c620111b3e3b0d24624425e4ff2b8118a19e272c"


def viable(row, draft):
    if draft["status"] != "ok" or row["human"].strip() == draft["text"].strip():
        return False
    human_words, model_words = (len(s.split()) for s in (row["human"], draft["text"]))
    return min(human_words, model_words) >= 55 and max(human_words, model_words) <= 2 * min(human_words, model_words)


def eligible_draws(rows, draws, policy):
    if [r["id"] for r in rows] != [d["id"] for d in draws] or any(d["policy"] != policy for d in draws):
        raise ValueError("unmatched or stale preference draws")
    return [(r, d) for r, d in zip(rows, draws, strict=True) if viable(r, d)]


def screened_pairs(inputs, ratings, policy):
    pairs = []
    for (row, draw), rating in zip(inputs, ratings, strict=True):
        if rating["id"] != row["id"]:
            raise ValueError("ratings lost source order")
        if rating["human"] and rating["draft"] and rating["human"]["score"] >= max(7, rating["draft"]["score"]):
            pairs.append({**row, "rejected": draw["text"], "policy": policy, "ratings": rating})
    return pairs


def run(size, screen, commit, *, extra=False):
    from critic import CRITIC, REVISION, load_templates, messages_for, parse_rating  # noqa: PLC0415
    from generate import assignment_seed, parse_completion, render_prompt  # noqa: PLC0415
    from generate_vllm import completion_ids  # noqa: PLC0415
    from splits import development_rubric  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    directory = ROOT / size
    source = ROOT / "data/preference.jsonl"
    digest = file_sha256(source)
    if digest != json.loads((ROOT / "data/manifest.json").read_bytes())["digests"]["preference"]:
        raise ValueError("preference source changed")
    rows = read_jsonl(source)[: 64 if size == "pilot" else 352]
    initial_rows = rows
    parent = directory
    extra = extra or (screen and size == "full" and (parent / "extra/draws.jsonl").is_file())
    if extra:
        if size != "full":
            raise ValueError("only the full pool has additional reserve groups")
        initial_report = parent / "initial-pair-selection.json"
        if not initial_report.exists():
            initial = json.loads((parent / "pair-selection.json").read_bytes())
            if initial["attempted"] != 352 or initial["quality_eligible"] >= 64:
                raise ValueError("additional draws require an insufficient initial pool")
            write_json(initial_report, initial)
            commit()
        source = ROOT / "data/extra-preference.jsonl"
        digest = file_sha256(source)
        rows = read_jsonl(source)
        if digest != EXTRA_SHA256 or len({r["id"] for r in initial_rows + rows}) != 608:
            raise ValueError("invalid supplementary preference groups")
        directory = parent / "extra"
    merged = parent / "sft/merged"
    receipt = json.loads((merged / "inkling2-vllm-export.json").read_bytes())
    policy = json_digest(receipt["files"])
    journal = Journal(directory / "pair-journal", commit=commit)
    model = ASSETS / "hf/hub" / ("models--" + CRITIC.replace("/", "--")) / "snapshots" / REVISION if screen else merged
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    templates = load_templates(ASSETS / "sources") if screen else None
    engine = None
    if screen:
        draws = read_jsonl(directory / "draws.jsonl")
        inputs = eligible_draws(rows, draws, policy)
    else:
        inputs = [(r, None) for r in rows]

    def compute(batch):
        nonlocal engine
        if engine is None:
            options = {} if screen else {"limit_mm_per_prompt": {"image": 0, "video": 0}}
            engine = LLM(
                model=str(model),
                max_model_len=8192,
                max_num_seqs=16,
                seed=17,
                gpu_memory_utilization=0.85,
                generation_config="vllm",
                **options,
            )
        queries, params = [], []
        for row, draw in batch:
            if screen:
                for text in (row["human"], draw["text"]):
                    message = messages_for({"prompt": row["prompt"], "text": text}, development_rubric[0], templates)
                    queries.append(
                        tokenizer.apply_chat_template(
                            message, tokenize=True, add_generation_prompt=True, return_dict=False
                        )
                    )
                    params.append(SamplingParams(temperature=0, max_tokens=384))
            else:
                queries.append(render_prompt(tokenizer, row, return_dict=False))
                params.append(
                    SamplingParams(
                        temperature=0.7,
                        top_p=0.8,
                        top_k=20,
                        seed=assignment_seed(17, row["id"]),
                        max_tokens=CAP,
                        stop_token_ids=[tokenizer.eos_token_id],
                        detokenize=False,
                    )
                )
        outputs = engine.generate([{"prompt_token_ids": ids} for ids in queries], params, use_tqdm=False)
        if len(queries) != len(outputs) or any(
            x.prompt_token_ids != q or not x.finished or len(x.outputs) != 1
            for q, x in zip(queries, outputs, strict=True)
        ):
            raise ValueError("inference returned a different assignment")
        if screen:
            ratings = [parse_rating(x.outputs[0].text) for x in outputs]
            return {
                "rows": [
                    {"id": row["id"], "human": a, "draft": b}
                    for (row, _), a, b in zip(batch, ratings[::2], ratings[1::2], strict=True)
                ]
            }
        records = []
        for (row, _), result in zip(batch, outputs, strict=True):
            ids = completion_ids(result.outputs[0], tokenizer.eos_token_id, CAP)
            text, status, _, _ = parse_completion(tokenizer, ids, CAP)
            records.append({"id": row["id"], "text": text, "status": status, "policy": policy})
        return {"rows": records}

    saved = []
    for offset in range(0, len(inputs), 16):
        batch = inputs[offset : offset + 16]
        key = {"rows": json_digest(batch), "policy": policy, "source": digest, "script": file_sha256(Path(__file__))}
        if screen:
            key.update(critic=REVISION, rubric=json_digest(development_rubric[0]))
        result = journal.compute("ratings" if screen else "draws", key, lambda batch=batch: compute(batch))
        saved.extend(result["rows"])
        logger.opt(lazy=True).info("Finished {} of {} preference assignments", lambda: len(saved), lambda: len(inputs))
    write_jsonl(directory / ("ratings.jsonl" if screen else "draws.jsonl"), saved)
    if not screen:
        commit()
        return {"rows": len(saved), "complete": sum(r["status"] == "ok" for r in saved)}
    pairs = screened_pairs(inputs, saved, policy)
    attempted, viable_count = len(rows), len(inputs)
    if extra:
        previous = eligible_draws(initial_rows, read_jsonl(parent / "draws.jsonl"), policy)
        prior_pairs = screened_pairs(previous, read_jsonl(parent / "ratings.jsonl"), policy)
        initial = json.loads(initial_report.read_bytes())
        if (len(previous), len(prior_pairs)) != (
            initial["length_and_completion_eligible"],
            initial["quality_eligible"],
        ):
            raise ValueError("the saved initial ratings differ from their selection report")
        pairs = prior_pairs + pairs
        attempted += len(initial_rows)
        viable_count += len(previous)
    target, minimum, multiple = (16, 8, 4) if size == "pilot" else (256, 64, 8)
    selected = pairs[: min(target, len(pairs) // multiple * multiple)]
    report = {
        "attempted": attempted,
        "length_and_completion_eligible": viable_count,
        "quality_eligible": len(pairs),
        "selected": len(selected),
        "genres": dict(Counter(r["genre"] for r in selected)),
    }
    if extra:
        report["initial"] = initial
        report["supplement"] = {
            "attempted": len(rows),
            "length_and_completion_eligible": len(inputs),
            "quality_eligible": len(pairs) - len(prior_pairs),
            "source_sha256": digest,
        }
    write_json(parent / "pair-selection.json", report)
    commit()
    if len(selected) < minimum or not any(r["genre"] == "creative" for r in selected):
        raise ValueError(f"insufficient quality-screened pairs: {report}")
    write_jsonl(parent / "pairs.jsonl", selected)
    commit()
    return report
