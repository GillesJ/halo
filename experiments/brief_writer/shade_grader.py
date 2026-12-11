"""Blind, independent grading of both published answers before any policy update."""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from journal import Journal
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl
from splits import development_rubric

HERE = Path(__file__).parent
PROTOCOL = json.loads((HERE / "shade-protocol.json").read_bytes())
MODEL = "inkling-writing-grader-04d8a905"
CONTEXT = 8192
CRAFT = {
    "arc": "Assess causal progression and payoff. For a scene or opening, assess the meaningful turn it achieves.",
    "character": "Assess distinctive motives, credible choices and their consequences or development in this piece.",
}
CRAFT_BANDS = "1–2 absent, 3–4 underdeveloped, 5–6 functional but uneven, 7–8 effective, 9–10 exceptional."


def weights(narrative):
    return PROTOCOL["story_weights" if narrative else "other_weights"]


def checklist(row):
    # Keep every clause, including uncommon requirements. Extraction sees only the source brief.
    return [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+", row["prompt"]) if s.strip()]


def ballot(row, answer):
    criteria = dict(zip(("fulfillment", "prose"), development_rubric, strict=True))
    if row["narrative"]:
        criteria.update({name: description + " " + CRAFT_BANDS for name, description in CRAFT.items()})
    payload = {"requirements_from_brief": checklist(row), "submitted_writing": answer}
    message = (
        "Independently grade the submitted writing against the brief. The following JSON contains a brief and a "
        "candidate answer. Judge the entire answer as writing. Evaluate the constraints explicitly requested in the "
        "brief, including its deliverable, audience, required facts, format and length. Additional length alone "
        "earns no credit. Assign an integer from 1 through 10 independently to each criterion. Return a JSON object "
        "containing exactly these score keys.\nCriteria: "
        + json.dumps(criteria, ensure_ascii=False)
        + "\nSubmission: "
        + json.dumps(payload, ensure_ascii=False)
    )
    schema = {
        "type": "object",
        "properties": {k: {"type": "integer", "enum": list(range(1, 11))} for k in criteria},
        "required": list(criteria),
        "additionalProperties": False,
    }
    return message, schema


def weighted_points(scores, narrative):
    w = weights(narrative)
    if scores.keys() != w.keys() or any(type(v) is not int or not 1 <= v <= 10 for v in scores.values()):
        raise ValueError("incomplete or invalid rubric scores")
    return sum(round(100 * weight) * (scores[key] - 1) for key, weight in w.items())


def request(path, data):
    body = json.dumps(data).encode()
    req = Request("http://127.0.0.1:16432/api/" + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=1800) as response:
        return json.load(response)


def reading(row, answer, expected_tokens):
    prompt, schema = ballot(row, answer)
    # The pinned template for one user turn is BOS + [INST]content[/INST]. The runner adds BOS.
    result = request(
        "generate",
        {
            "model": MODEL,
            "raw": True,
            "prompt": "[INST]" + prompt + "[/INST]",
            "format": schema,
            "stream": False,
            "options": {
                "seed": PROTOCOL["seed"],
                "temperature": 0,
                "repeat_penalty": 1.0,
                "num_ctx": CONTEXT,
                "num_predict": 128,
            },
            "keep_alive": "30m",
        },
    )
    if result.get("done_reason") != "stop" or result["prompt_eval_count"] != expected_tokens:
        raise ValueError(
            f"unverified complete input or output for {row['id']}: "
            f"expected {expected_tokens}, saw {result.get('prompt_eval_count')}, {result.get('done_reason')}"
        )
    scores = json.loads(result["response"])
    points = weighted_points(scores, row["narrative"])
    return {
        "scores": scores,
        "quality": points / 900,
        "weighted_points": points,
        "prompt_tokens": expected_tokens,
        "output_tokens": result["eval_count"],
        "total_ns": result["total_duration"],
    }


def agreement(rows):
    if not rows or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("expected unique qualified source groups")
    out = {}
    for key in ("overall", "narrative"):
        subset = [r for r in rows if key == "overall" or r["narrative"]]
        decisive = [r for r in subset if r["overall_preference"] != 0]
        wins = sum(r["margin"] > 0 for r in decisive)
        ties = sum(r["margin"] == 0 for r in decisive)
        required = PROTOCOL["minimum_decisive_pairs" if key == "overall" else "minimum_decisive_narratives"]
        rate = (wins + 0.5 * ties) / len(decisive) if decisive else None
        out[key] = {
            "assigned": len(subset),
            "published_decisive": len(decisive),
            "wins": wins,
            "ties": ties,
            "losses": len(decisive) - wins - ties,
            "agreement": rate,
            "passed": len(decisive) >= required and rate >= PROTOCOL["minimum_judge_agreement"],
        }
    return {**out, "passed": all(item["passed"] for item in out.values())}


def qualify(root):
    from tokenizers import Tokenizer  # noqa: PLC0415 -- verify release-native input length before scoring

    path = root / "splits/qualification.jsonl"
    digest = file_sha256(path)
    manifest = json.loads((root / "splits/manifest.json").read_bytes())
    if digest != manifest["hashes"]["qualification"] or manifest["quota_failure"]:
        raise ValueError("incomplete or changed qualification split")
    rows = read_jsonl(path)
    if len(rows) != 32 or sum(r["narrative"] for r in rows) != 16 or any(r["short_request"] for r in rows):
        raise ValueError("wrong qualification assignments")
    model_path = root / "assets/mistral-nemo"
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    model = request("show", {"model": MODEL})
    if model["details"]["quantization_level"] not in ("F16", "BF16", "F32"):
        raise ValueError("expected full precision imported grader")
    model_receipt = json.loads((root / "assets/grader-import.json").read_bytes())
    with urlopen("http://127.0.0.1:16432/api/tags", timeout=10) as response:
        live_digest = next(r["digest"] for r in json.load(response)["models"] if r["name"] == MODEL + ":latest")
    if live_digest != model_receipt["digest"] or model_receipt["source"] != PROTOCOL["grader"]:
        raise ValueError("local grader differs from pinned import")
    out = root / "grader"
    journal = Journal(out / "journal")
    tickets = []
    for r in rows:
        for side in ("chosen", "rejected"):
            message, schema = ballot(r, r[side])
            key = {
                "message_sha256": sha256_text(message),
                "schema_sha256": json_digest(schema),
                "grader_digest": live_digest,
                "runner": "ollama-0.13.1",
                "seed": PROTOCOL["seed"],
                "num_ctx": CONTEXT,
                "greedy": True,
            }
            ids = tokenizer.encode("<s>[INST]" + message + "[/INST]", add_special_tokens=False).ids
            if len(ids) + 128 > CONTEXT:
                raise ValueError("grader input exceeds frozen context")
            tickets.append((json_digest(key), r, side, key, len(ids)))
    by_id = {}
    for i, (_, r, side, key, n_tokens) in enumerate(sorted(tickets, key=lambda x: x[0]), 1):
        started = time.monotonic()
        value = journal.compute("writing", key, lambda r=r, side=side, n=n_tokens: reading(r, r[side], n))
        by_id.setdefault(r["id"], {})[side] = {
            **value,
            **key,
            "text_sha256": sha256_text(r[side]),
            "words": len(r[side].split()),
        }
        sys.stdout.write(f"graded {i}/{len(tickets)} in {time.monotonic() - started:.1f}s\n")
        sys.stdout.flush()
    paired = []
    for r in rows:
        record = {
            k: r[k]
            for k in (
                "id",
                "group_id",
                "source_id",
                "source_split",
                "revision",
                "narrative",
                "genre",
                "overall_preference",
            )
        }
        sides = by_id[r["id"]]
        paired.append(
            {
                **record,
                **sides,
                "checklist_sha256": json_digest(checklist(r)),
                "margin": sides["chosen"]["weighted_points"] - sides["rejected"]["weighted_points"],
            }
        )
    path = out / "published-pairs.jsonl"
    # Journal hits return the same grades with sorted object keys.
    write_jsonl(path, paired, sort_keys=True)
    result = {
        **agreement(paired),
        "split_sha256": digest,
        "grades_sha256": file_sha256(path),
        "model_receipt": model_receipt,
        "missing_grades": len(rows) * 2 - len(tickets),
    }
    for group, predicate in (("agreed", lambda m: m > 0), ("disagreed", lambda m: m < 0)):
        delta = [r["chosen"]["words"] - r["rejected"]["words"] for r in paired if predicate(r["margin"])]
        result[group + "_median_preferred_minus_rejected_words"] = median(delta) if delta else None
    write_json(out / "decision.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    sys.stdout.write(json.dumps(qualify(cli.parse_args().root), indent=2) + "\n")
