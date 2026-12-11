"""Verify prose quality before using human and detector preferences in the same Halo fit."""

import json
import os
from collections import Counter
from pathlib import Path

from journal import Journal
from loguru import logger
from records import file_sha256, index_by_id, json_digest, read_jsonl, write_json, write_jsonl


def qualified_pairs(rows, grades):
    for row, grade in zip(rows, grades, strict=True):
        if row["id"] != grade["id"]:
            raise ValueError("prose ratings differ from the training assignments")
        if row.get("require_fulfillment"):
            fulfillment = grade["fulfillment"]
            if fulfillment["id"] != row["id"]:
                raise ValueError("fulfillment ratings differ from the training assignments")
            win, lose = fulfillment["chosen"], fulfillment["rejected"]
            if not win or not lose or win["score"] < 8 or win["score"] <= lose["score"]:
                continue
        a, b = grade["chosen"], grade["rejected"]
        if a and b and a["score"] >= max(8, b["score"]):
            yield {**row, "prose": grade}


def select_pairs(rows, grades):
    seen = Counter()
    accepted = []
    for row in qualified_pairs(rows, grades):
        if seen[row["genre"]] < 32:
            accepted.append(row)
            seen[row["genre"]] += 1
    specialized = len(accepted) - seen["explanatory"]
    count = (specialized + min(specialized, seen["explanatory"])) // 8 * 8
    available = count // 2
    selected = []
    for row in accepted:
        if row["genre"] == "explanatory":
            if not available:
                continue
            available -= 1
        selected.append(row)
    return selected[:count]


def training_rows(folder, pilot):
    selection = json.loads((folder / "selection.json").read_bytes())
    paths = [folder / p for p in ("prose-input.jsonl", "prose-ratings.jsonl", "train-pairs.jsonl")]
    if any(
        file_sha256(p) != selection[k]
        for p, k in zip(paths, ("inputs_sha256", "ratings_sha256", "pairs_sha256"), strict=True)
    ):
        raise ValueError("the training prose screen changed")
    rows = read_jsonl(paths[2])
    if rows != select_pairs(read_jsonl(paths[0]), read_jsonl(paths[1])):
        raise ValueError("the chosen training pairs differ from their prose screen")
    if not selection["qualifies"] or len(rows) < 64 or sum(r["genre"] == "creative" for r in rows) < 16:
        raise ValueError("insufficient prose-screened training briefs")
    return rows[:16] if pilot else rows


def selected_folder(folder):
    for candidate in (folder, folder / "helpsteer2"):
        receipt = candidate / "selection.json"
        if not receipt.exists() or json.loads(receipt.read_bytes())["qualifies"]:
            return candidate
    return folder / "derived"


def run(folder, assets, commit, *, paper=False):
    from critic import CRITIC, REVISION, load_templates, messages_for, parse_rating  # noqa: PLC0415
    from splits import development_rubric  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    audit = json.loads((folder / "audit.json").read_bytes())
    source = folder / "prose-input.jsonl"
    if file_sha256(source) != audit["inputs_sha256"]:
        raise ValueError("prose screening inputs differ from the local data audit")
    rows = read_jsonl(source)
    index_by_id(rows)
    if (
        len({r["group_id"] for r in rows}) != len(rows)
        or dict(Counter(r["genre"] for r in rows)) != audit["combined_by_genre"]
    ):
        raise ValueError("duplicate or mismatched training sources")
    model = assets / "hf/hub" / ("models--" + CRITIC.replace("/", "--")) / "snapshots" / REVISION
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    templates = load_templates(assets / "sources")
    journal = Journal(folder / "prose-journal", commit=commit)
    engine = None

    def side_order(row):
        if paper and int(json_digest(row["id"])[0], 16) % 2:
            return ("rejected", "chosen")
        return ("chosen", "rejected")

    def grade(batch, criterion):
        nonlocal engine
        if engine is None:
            engine = LLM(
                model=str(model),
                max_model_len=8192,
                max_num_seqs=32,
                seed=17,
                gpu_memory_utilization=0.85,
                generation_config="vllm",
            )
        queries = [
            tokenizer.apply_chat_template(
                messages_for({"prompt": r["prompt"], "text": r[side]}, criterion, templates),
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
            for r in batch
            for side in side_order(r)
        ]
        if any(len(q) + 384 > 8192 for q in queries):
            raise ValueError("a training example exceeds the critic context")
        outputs = engine.generate(
            [{"prompt_token_ids": q} for q in queries], SamplingParams(temperature=0, max_tokens=384), use_tqdm=False
        )
        if any(
            q != o.prompt_token_ids or not o.finished or len(o.outputs) != 1
            for q, o in zip(queries, outputs, strict=True)
        ):
            raise ValueError("the judge changed a training assignment")
        answers = [parse_rating(o.outputs[0].text) for o in outputs]
        return {
            "rows": [
                {"id": r["id"], **dict(zip(side_order(r), (a, b), strict=True))}
                for r, a, b in zip(batch, answers[::2], answers[1::2], strict=True)
            ]
        }

    ratings = []
    if folder.name in ("helpsteer2", "derived"):
        prior = folder.parent if folder.name == "helpsteer2" else folder.parent / "helpsteer2"
        earlier = json.loads((prior / "selection.json").read_bytes())
        if (
            earlier["qualifies"]
            or file_sha256(prior / "prose-input.jsonl") != audit["earlier_sha256"]
            or earlier["inputs_sha256"] != audit["earlier_sha256"]
            or file_sha256(prior / "prose-ratings.jsonl") != earlier["ratings_sha256"]
        ):
            raise ValueError("the supplemental screen requires the verified earlier shortfall")
        previous = read_jsonl(prior / "prose-input.jsonl")
        ratings = read_jsonl(prior / "prose-ratings.jsonl")
        if rows[: len(previous)] != previous or len(ratings) != len(previous):
            raise ValueError("the supplement changed earlier assignments")

    def score(batch, criterion):
        key = {
            "rows": json_digest(batch),
            "criterion": json_digest(criterion),
            "critic": REVISION,
            "script": file_sha256(Path(__file__)),
        }
        return journal.compute("prose", key, lambda: grade(batch, criterion))["rows"]

    for offset in range(len(ratings), len(rows), 16):
        batch = rows[offset : offset + 16]
        prose = score(batch, development_rubric[1])
        if paper or folder.name == "derived":
            if not all(r.get("require_fulfillment") for r in batch):
                raise ValueError("derived ratings require an independent fulfillment screen")
            prose = [dict(p, fulfillment=f) for p, f in zip(prose, score(batch, development_rubric[0]), strict=True)]
        ratings.extend(prose)
        logger.opt(lazy=True).info(
            "Finished prose screen for {} of {} paired briefs", lambda: len(ratings), lambda: len(rows)
        )
    selected = list(qualified_pairs(rows, ratings)) if paper else select_pairs(rows, ratings)
    write_jsonl(folder / "prose-ratings.jsonl", ratings)
    write_jsonl(folder / "train-pairs.jsonl", selected)
    groups = dict(Counter(r["genre"] for r in selected))
    summary = {
        "selected": len(selected),
        "genres": groups,
        "qualifies": len(selected) >= 64 and groups.get("creative", 0) >= 16,
        "inputs_sha256": audit["inputs_sha256"],
        "pairs_sha256": file_sha256(folder / "train-pairs.jsonl"),
        "ratings_sha256": file_sha256(folder / "prose-ratings.jsonl"),
    }
    write_json(folder / "selection.json", summary)
    commit()
    return summary
