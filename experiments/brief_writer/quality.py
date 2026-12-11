"""Blind ratings bound to the exact prompt, visible answer and ordered rubric."""

import json
import secrets
from pathlib import Path
from statistics import mean

from records import file_sha256, read_jsonl, sha256_text

BALLOT_FIELDS = ("rating_id", "prompt", "text", "rubric")


def reader_protocol():
    return {"method": "reader", "code_sha256": file_sha256(Path(__file__))}


def ballot_digest(ballot):
    fixed = {field: ballot[field] for field in BALLOT_FIELDS}
    return sha256_text(json.dumps(fixed, ensure_ascii=False, sort_keys=True))


def reader_packet(instances, pending="awaiting_reader", ballot_nonce=None):
    packet = []
    for row in instances:
        if "rubric" not in row:
            continue
        if row["status"] != "ok":
            row["quality"] = {"status": "incomplete_generation", "mean": None}
            continue
        ballot = {k: row[k] for k in ("prompt", "text", "rubric")}
        ballot["rating_id"] = (
            sha256_text(f"{ballot_nonce}/{row['id']}")[:32] if ballot_nonce is not None else secrets.token_hex(16)
        )
        packet.append({**ballot, "scores": [None] * len(row["rubric"])})
        row["rating_id"] = ballot["rating_id"]
        row["ballot_sha256"] = ballot_digest(ballot)
        row["quality"] = {"status": pending, "mean": None}
    if ballot_nonce is None:
        secrets.SystemRandom().shuffle(packet)
    else:
        packet.sort(key=lambda ballot: ballot["rating_id"])
    return packet


def apply_ratings(instances, path, rater):
    if not rater.strip():
        raise ValueError("specify the rater for the imported scores")
    assigned = {r["rating_id"]: r for r in instances if "rating_id" in r}
    for row in assigned.values():
        if "scores" in row["quality"] and row["quality"]["rater"] != rater:
            raise ValueError("use the original run for a different reader")
    seen = set()
    for ballot in read_jsonl(path):
        key = ballot["rating_id"]
        if key not in assigned or key in seen:
            raise ValueError("unassigned or repeated rating ID")
        row = assigned[key]
        if ballot_digest(ballot) != row["ballot_sha256"]:
            raise ValueError("reader changed the prompt, answer or rubric")
        scores = ballot.get("scores")
        if (
            not isinstance(scores, list)
            or len(scores) != len(row["rubric"])
            or any(s is not None and (type(s) is not int or not 1 <= s <= 10) for s in scores)
        ):
            raise ValueError("supply one integer from 1 through 10 per criterion, or null")
        previous = row["quality"].get("scores", [None] * len(scores))
        if any(a is not None and b is not None and a != b for a, b in zip(previous, scores, strict=True)):
            raise ValueError("conflicting scores from the same reader")
        scores = [a if b is None else b for a, b in zip(previous, scores, strict=True)]
        complete = None not in scores
        row["quality"] = {
            "status": "rated" if complete else "incomplete_rating",
            "mean": mean(scores) if complete else None,
            "scores": scores,
            "rater": rater,
        }
        seen.add(key)
    for key in assigned.keys() - seen:
        if "scores" not in assigned[key]["quality"]:
            assigned[key]["quality"] = {"status": "awaiting_reader", "mean": None}
