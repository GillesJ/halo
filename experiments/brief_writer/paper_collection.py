"""Screen one immutable shard of Inkling drafts and measure paper-scale feasibility."""

import json
from collections import Counter

from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl
from writer_release import BASE, REVISION
from writing_requests import direct_request

GENRES = ("creative", "article", "copy", "explanatory")
PUBLISHED_METHODS = ("dpo-pedrotti", "dpo-published-mix", "dpo-published-edits")
PAPER_METHODS = ("dpo-paper", "dpo-paper-ld", *PUBLISHED_METHODS)
SPLIT_TARGETS = {"pilot": (4, 1), "screened-pilot": (16, 3), "full": (1750, 64)}
INTAKES = ("intake", "marketing", "grounded", "ultrachat", "reserved", "questions", "topics")


def published_counts(method, size):
    if method not in PUBLISHED_METHODS or size not in ("screened-pilot", "full"):
        raise ValueError("invalid published preference arm")
    n, v = (64, 12) if size == "screened-pilot" else (7000, 256)
    if method == "dpo-pedrotti":
        train = {"pedrotti": n}
    elif method == "dpo-published-mix":
        train = {"pedrotti": n // 2, "litbench": n // 2}
    else:
        if size == "full":
            raise ValueError("the Beemo ablation is pilot-only")
        train = {"pedrotti": 32, "litbench": 16, "beemo": 16}
    return {"train": train, "validation": {"pedrotti": v // 2, "litbench": v // 2}}


def split_folder(root, size, method):
    return root / "paper/published" / method / size if method in PUBLISHED_METHODS else root / "paper" / size


def published_splits(folder, method, size):
    manifest = json.loads((folder / "splits.json").read_bytes())
    counts = published_counts(method, size)
    if (manifest["method"], manifest["size"], manifest["counts"]) != (method, size, counts):
        raise ValueError("published split configuration differs from the requested arm")
    used, parts = set(), []
    for role, quotas in counts.items():
        path = folder / f"{role}.jsonl"
        if file_sha256(path) != manifest["hashes"][role]:
            raise ValueError("published split hash mismatch")
        rows = read_jsonl(path)
        if Counter(r["dataset"] for r in rows) != quotas:
            raise ValueError("incomplete published source quotas")
        for r in rows:
            group = r["group_id"]
            if group in used or r["source_split"] != "train" or reserved_group(group) != (role == "validation"):
                raise ValueError("invalid published preference group or source partition")
            used.add(group)
        parts.append(rows)
    return parts


def shard_folder(root, genre, shard, intake="intake"):
    allowed = (genre == "mixed" and shard == 0) if intake == "reserved" else genre in GENRES
    if intake not in INTAKES or not allowed or type(shard) is not int or shard < 0:
        raise ValueError("invalid paper collection shard")
    return root / "paper" / intake / genre / (f"direct-{shard}" if shard else "0")


def verified_pilot(root):
    path = root / "pilot/dpo-paper/trained.json"
    if path.exists():
        pilot = json.loads(path.read_bytes())
        if pilot.get("steps") == 4 and 2 in pilot.get("resumed_at", []):
            return
    raise ValueError("the four-step paper DPO pilot must finish and recover optimizer step two")


def verify_published_pilot(root, method):
    folder = root / "screened-pilot" / method
    result = json.loads((folder / "trained.json").read_bytes())
    report = json.loads((folder / "comparison/comparison.json").read_bytes())
    if (
        result["steps"] != 8
        or report["conditions"]["suite"] != "development"
        or report["seeds"] != [17]
        or report["writers"]["base"] != {"model": BASE, "revision": REVISION, "adapter": None}
        or report["writers"]["candidate"]["adapter"]["adapter_model.safetensors"] != result["adapter_sha256"]
        or report["observed_development_gate"] is not True
    ):
        raise ValueError(f"{method} must pass the paired development comparison before its full fit")


def reserved_group(group_id):
    return int(sha256_text("reserved-17/" + group_id)[:8], 16) % 16 == 0


def is_validation_group(row):
    return row.get("label_source") == "blinded_open_critic" and reserved_group(row["group_id"])


def bulk_ready(root):
    verified_pilot(root)
    if not json.loads((root / "paper/calibration.json").read_bytes())["sufficient_at_measured_yield"]:
        raise ValueError("the inventoried corpus cannot support the paper-scale fit at measured yields")


def screen(folder, commit):
    from generate import assignment_seed  # noqa: PLC0415
    from journal import Journal  # noqa: PLC0415
    from loguru import logger  # noqa: PLC0415
    from policy_data import label  # noqa: PLC0415
    from training_data import Overlap  # noqa: PLC0415
    from training_mage import training_scorer  # noqa: PLC0415

    receipt = json.loads((folder / "draws-receipt.json").read_bytes())
    if receipt["settings"]["seeds"] != [17, 29] or receipt["settings"]["revision"] != REVISION:
        raise ValueError("the paper screen requires the registered vanilla checkpoint and draw seeds")
    for name, key in (("assignments", "assignments_sha256"), ("draws", "draws_sha256")):
        if file_sha256(folder / (name + ".jsonl")) != receipt[key]:
            raise ValueError("changed paper draw shard")
    prompts, draws = (read_jsonl(folder / (n + ".jsonl")) for n in ("assignments", "draws"))
    if receipt["count"] != len(prompts):
        raise ValueError("incomplete draws")
    scores, protocol = training_scorer(Journal(folder / "mage-journal"))
    overlap = Overlap()
    for r in prompts:
        overlap.check(r["prompt"], insert=True)
    records, accepted = [], []
    for done, (r, d) in enumerate(zip(prompts, draws, strict=True), 1):
        if (
            r["id"] != d["id"]
            or sha256_text(r["prompt"]) != d["prompt_sha256"]
            or d["writer_revision"] != REVISION
            or [a["seed"] for a in d["answers"]] != [17, 29]
            or any(
                a["item_seed"] != assignment_seed(a["seed"], r["id"]) or sha256_text(a["text"]) != a["text_sha256"]
                for a in d["answers"]
            )
        ):
            raise ValueError("invalid draft provenance")
        decision = label(d, overlap, scores)
        if decision:
            row = {
                **r,
                **decision,
                "writer_revision": REVISION,
                "require_fulfillment": True,
                "label_source": "blinded_open_critic",
            }
            records.append(row)
            if decision["eligible"]:
                accepted.append(row)
        if done % 32 == 0:
            commit()
            logger.opt(lazy=True).info(
                "Detector screening saved {} of {} briefs, {} eligible for editorial grading",
                lambda done=done: done,
                lambda: len(prompts),
                lambda: len(accepted),
            )
    write_jsonl(folder / "source-audit.jsonl", records)
    write_jsonl(folder / "prose-input.jsonl", accepted)
    audit = {
        "assigned": len(prompts),
        "eligible": len(accepted),
        "scoreable": len(records),
        "inputs_sha256": file_sha256(folder / "prose-input.jsonl"),
        "combined_by_genre": dict(Counter(r["genre"] for r in accepted)),
        "protocol": protocol,
        "draws_sha256": receipt["draws_sha256"],
    }
    write_json(folder / "audit.json", audit)
    commit()
    return audit


def grade(folder, assets, commit):
    from prose_screen import run  # noqa: PLC0415

    audit = json.loads((folder / "audit.json").read_bytes())
    if audit["inputs_sha256"] != file_sha256(folder / "prose-input.jsonl"):
        raise ValueError("changed detector screen")
    if audit["eligible"]:
        return run(folder, assets, commit, paper=True)
    for name in ("prose-ratings", "train-pairs"):
        write_jsonl(folder / (name + ".jsonl"), [])
    summary = {
        "selected": 0,
        "genres": {},
        "inputs_sha256": audit["inputs_sha256"],
        "ratings_sha256": file_sha256(folder / "prose-ratings.jsonl"),
        "pairs_sha256": file_sha256(folder / "train-pairs.jsonl"),
    }
    write_json(folder / "selection.json", summary)
    commit()
    return summary


def screened_pairs(folder):
    receipt = json.loads((folder / "selection.json").read_bytes())
    path = folder / "train-pairs.jsonl"
    if file_sha256(path) != receipt["pairs_sha256"]:
        raise ValueError("screened pairs differ from receipt")
    return read_jsonl(path) if path.stat().st_size else []


def selection_digest(root):
    paths = [root / "full/human-preferences/derived/selection.json"]
    for intake in INTAKES:
        paths.extend(sorted((root / "paper" / intake).glob("*/*/selection.json")))
    return json_digest([(p.relative_to(root).as_posix(), file_sha256(p)) for p in paths])


def source_yields(root, intake, upper_hourly):
    inventory = json.loads((root / "paper" / intake / "inventory.json").read_bytes())
    genres = {}
    for genre, corpus in inventory["inventory"].items():
        folder = shard_folder(root, genre, 0, intake)
        if intake != "intake" and not (folder / "timing.json").exists():
            continue
        draw = json.loads((folder / "draws-receipt.json").read_bytes())
        timing = json.loads((folder / "timing.json").read_bytes())
        rows = screened_pairs(folder)
        count = sum(direct_request(r) for r in rows)
        assigned = draw["count"]
        available = corpus["count"]
        if assigned != min(256, available):
            raise ValueError("incomplete calibration shard")
        gpu_wall = timing["draw_seconds"] + timing["grade_seconds"]
        generation = sum(draw["batch_seconds"])
        # Match the host ledger's startup allowance for two GPU calls and one CPU call.
        upper = (upper_hourly * (gpu_wall + 600) + 1.5 * (timing["screen_seconds"] + 300)) / 3600
        genres[genre] = {
            "assigned": assigned,
            "accepted": count,
            "passed_original_screen": len(rows),
            "available_briefs": available,
            "remaining_briefs": available - assigned,
            "projected_pairs": int(available * count / assigned),
            "wall_seconds": timing,
            "cost_upper_usd": upper,
            "upper_usd_per_pair": upper / count if count else None,
            "vllm_generation_seconds": generation,
            "projected_writer_generation_gpu_hours_for_1814": generation / 3600 * 1814 / count if count else None,
            "projected_writer_and_critic_wall_hours_including_queue_for_1814": (
                gpu_wall / 3600 * 1814 / count if count else None
            ),
        }
    return {"genres": genres, "inventory_sha256": json_digest(inventory)}


def calibration(root, upper_hourly):
    sources = {"intake": source_yields(root, "intake", upper_hourly)}
    for intake in INTAKES[1:]:
        if intake == "reserved":
            continue
        if (root / "paper" / intake / "inventory.json").exists():
            sources[intake] = source_yields(root, intake, upper_hourly)
    projected = {g: sum(s["genres"].get(g, {}).get("projected_pairs", 0) for s in sources.values()) for g in GENRES}
    result = {
        "sources": sources,
        "projected_pairs": projected,
        "sufficient_at_measured_yield": all(n >= 1814 for n in projected.values()),
    }
    write_json(root / "paper/calibration.json", result)
    return result
