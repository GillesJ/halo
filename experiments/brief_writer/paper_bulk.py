"""Collect only genres that still need unique training or validation pairs, then freeze both splits."""

import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from random import Random

from paper_collection import (
    GENRES,
    INTAKES,
    SPLIT_TARGETS,
    bulk_ready,
    is_validation_group,
    reserved_group,
    screened_pairs,
    selection_digest,
    shard_folder,
)
from records import file_sha256, read_jsonl, write_json, write_jsonl
from writing_requests import direct_request


def direct_shards(root, intake, genre):
    first = shard_folder(root, genre, 0, intake)
    inventory = first.parent / "inventory.jsonl"
    expected = json.loads((first.parents[1] / "inventory.json").read_bytes())["inventory"][genre]
    if file_sha256(inventory) != expected["sha256"]:
        raise ValueError("the inventoried source changed before full collection")
    rows = read_jsonl(inventory)
    if rows[:256] != read_jsonl(first / "assignments.jsonl") or len(rows) != expected["count"]:
        raise ValueError("the pilot assignments differ from the inventoried first batch")
    eligible = [r for r in rows[256:] if direct_request(r)]
    for offset in range(0, len(eligible), 256):
        shard = 1 + offset // 256
        folder = shard_folder(root, genre, shard, intake)
        path, batch = folder / "assignments.jsonl", eligible[offset : offset + 256]
        if path.exists():
            if read_jsonl(path) != batch:
                raise ValueError(f"refusing to change frozen full assignments at {path}")
        else:
            write_jsonl(path, batch)
        source = {"count": len(batch), "assignments_sha256": file_sha256(path)}
        manifest = folder / "source.json"
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != source:
                raise ValueError(f"changed full assignment receipt at {manifest}")
        else:
            write_json(manifest, source)
        yield shard


def collection_queue(root, genre, sources):
    queue = []
    for intake, report in sources.items():
        stats = report["genres"].get(genre)
        if not stats or not stats["accepted"]:
            continue
        sample = read_jsonl(shard_folder(root, genre, 0, intake) / "assignments.jsonl")
        # Full batches contain only direct requests. Estimate cost per pair at that composition.
        cost = stats["upper_usd_per_pair"] * sum(map(direct_request, sample)) / len(sample)
        if cost <= 0:
            raise ValueError(f"{intake}/{genre} has no qualifying assignments in its calibration")
        for shard in direct_shards(root, intake, genre):
            queue.append((shard * cost, shard, intake))
    return sorted(queue)


def inventory_yield(genre, observed, samples, remaining):
    """Predict screened pairs at inventory exhaustion using one shared yield per source and trial."""
    rng = Random(f"inkling-supply-17-{genre}")
    n_train, n_valid = SPLIT_TARGETS["full"]
    trials = 50_000
    train_counts, valid_counts = [], []
    successes = 0
    sources = sorted(remaining)
    for _ in range(trials):
        train, valid = observed["train"], observed["validation"]
        for intake in sources:
            accepted, direct = samples[intake]
            rate = rng.betavariate(accepted + 0.5, direct - accepted + 0.5)
            train += rng.binomialvariate(remaining[intake]["train"], rate)
            valid += rng.binomialvariate(remaining[intake]["validation"], rate)
        successes += train >= n_train and valid >= n_valid
        train_counts.append(train)
        valid_counts.append(valid)
    result = {
        "trials": trials,
        "both_quotas_met": successes,
        "remaining_groups": sum(r.total() for r in remaining.values()),
    }
    for name, counts in (("train", train_counts), ("validation", valid_counts)):
        counts.sort()
        result[f"{name}_p05_p50_p95"] = [counts[int(q * (trials - 1))] for q in (0.05, 0.5, 0.95)]
    return result


def forecast(root, genre, sources, queue, observed, visited):
    """Apply measured yields to the actual roles in each uncollected batch, in dispatch order."""
    train, validation = observed["train"], observed["validation"]
    briefs = batches = 0
    generation = allowance = 0.0
    wall = Counter()
    samples, remaining = {}, {}
    for _, shard, intake in queue:
        folder = shard_folder(root, genre, shard, intake)
        if folder in visited:
            continue
        stats = sources[intake]["genres"][genre]
        if intake not in samples:
            sample = read_jsonl(shard_folder(root, genre, 0, intake) / "assignments.jsonl")
            samples[intake] = stats["accepted"], sum(map(direct_request, sample))
            remaining[intake] = Counter()
        rows = read_jsonl(folder / "assignments.jsonl")
        held = sum(reserved_group(r["group_id"]) for r in rows)
        remaining[intake].update(train=len(rows) - held, validation=held)
        if train >= 1750 and validation >= 64:
            continue
        accepted, direct = samples[intake]
        rate = accepted / direct
        train += rate * (len(rows) - held)
        validation += rate * held
        briefs += len(rows)
        batches += 1
        generation += stats["vllm_generation_seconds"] * len(rows) / stats["assigned"]
        # Charge a full batch's cold-start and queue allowances even for the short last shard.
        allowance += stats["cost_upper_usd"]
        wall.update(stats["wall_seconds"])
    return {
        "screened_train": observed["train"],
        "screened_validation": observed["validation"],
        "reaches_both_at_sample_rate": train >= 1750 and validation >= 64,
        "expected_train": train,
        "expected_validation": validation,
        "additional_briefs": briefs,
        "additional_batches": batches,
        "writer_generation_hours": generation / 3600,
        "projected_stage_wall_hours": {k: v / 3600 for k, v in wall.items()},
        "collection_planning_usd": allowance,
        "inventory_yield": inventory_yield(genre, observed, samples, remaining),
    }


def next_jobs(root, remaining, counts, targets, visited, pending):
    """Share four slots, counting every assigned row in flight as a potential success."""
    busy = Counter(g for g, _, _ in pending)
    possible = {g: counts[g].copy() for g in GENRES}
    assigned = set(visited)
    for (g, intake, shard), roles in pending.items():
        folder = shard_folder(root, g, shard, intake)
        if folder not in visited:
            possible[g].update(roles)
        assigned.add(folder)
    for _ in range(len(GENRES) - len(pending)):
        for g in sorted(GENRES, key=busy.__getitem__):
            if all(possible[g][k] >= n for k, n in targets[g].items()):
                continue
            item = next(((s, i) for _, s, i in remaining[g] if shard_folder(root, g, s, i) not in assigned), None)
            if item is None:
                if not busy[g]:
                    raise ValueError(f"{g} exhausted its calibrated briefs with {dict(counts[g])} screened groups")
                continue
            shard, intake = item
            folder = shard_folder(root, g, shard, intake)
            rows = read_jsonl(folder / "assignments.jsonl")
            held = sum(reserved_group(r["group_id"]) for r in rows)
            roles = {"train": len(rows) - held, "validation": held}
            yield (g, intake, shard), roles
            assigned.add(folder)
            busy[g] += 1
            possible[g].update(roles)
            break
        else:
            break


def build(root, call, retry, *, estimate_only=False):
    if not estimate_only:
        bulk_ready(root)
    paper = root / "paper"
    sources = json.loads((paper / "calibration.json").read_bytes())["sources"]
    remaining = {g: collection_queue(root, g, sources) for g in GENRES}
    visited, groups = set(), set()
    counts = {g: Counter() for g in GENRES}
    targets = {g: {"train": 1750, "validation": 64} for g in GENRES}

    def tally(folder, old=False):
        if folder in visited or not (folder / "train-pairs.jsonl").is_file():
            return
        for r in screened_pairs(folder):
            if not direct_request(r):
                continue
            if r["group_id"] in groups:
                raise ValueError(f"duplicate screened source group {r['group_id']}")
            groups.add(r["group_id"])
            counts[r["genre"]]["validation" if not old and is_validation_group(r) else "train"] += 1
        visited.add(folder)

    def collect(job):
        genre, intake, shard = job
        cmd = [
            sys.executable,
            Path(__file__).with_name("paper_control.py"),
            "collect",
            "--genre",
            genre,
            "--intake",
            intake,
            "--shard",
            str(shard),
        ]
        subprocess.run([*cmd, "--retry"] if retry else cmd, check=True)

    tally(root / "full/human-preferences/derived", old=True)

    def refresh():
        for intake in INTAKES:
            for path in (paper / intake).glob("*/*/selection.json"):
                tally(path.parent)

    refresh()
    projection = {g: forecast(root, g, sources, remaining[g], counts[g], visited) for g in GENRES}
    write_json(paper / "collection-forecast.json", projection)
    if estimate_only:
        return projection
    short = [g for g, report in projection.items() if not report["reaches_both_at_sample_rate"]]
    if short:
        raise ValueError(f"measured yields do not cover both frozen quotas for {short}. See collection-forecast.json")
    running = {}
    with ThreadPoolExecutor(max_workers=len(GENRES)) as workers:
        while True:
            refresh()
            need = [g for g in GENRES if any(counts[g][k] < n for k, n in targets[g].items())]
            if not need and not running:
                value = call("freeze", "full", selection_digest(root), timeout=2400, rate=1.5, retry=retry)
                if "hashes" in value:
                    return value
                for g, roles in value["roles"].items():
                    targets[g] = {
                        k: counts[g][k] + max(0, n - roles[k]) for k, n in (("train", 1750), ("validation", 64))
                    }
                    if min(value["preferred_length"][g].values()) == 0:
                        targets[g]["train"] += 1
                continue
            for job, roles in next_jobs(root, remaining, counts, targets, visited, dict(running.values())):
                g, intake, shard = job
                print(f"{g} screened {dict(counts[g])}. Collecting {intake} shard {shard}.", flush=True)  # noqa: T201
                running[workers.submit(collect, job)] = (job, roles)
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                future.result()
                del running[future]
