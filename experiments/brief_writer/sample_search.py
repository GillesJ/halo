"""Find the Space's sample briefs on the Space itself: ``screen`` answers candidate briefs on frozen seeds, four at a
time, as a noisy shortlist; ``confirm ID...`` replays chosen briefs' seeds one request at a time, twice; ``freeze ID...`` writes them to
demo-samples.json with their recorded answers, refused unless every replay matches and each brief passes on at least
``MIN_PASSES`` seeds.

Every answer is appended to ``RESULTS``; the Space must be private, with ``DEMO_HOURLY_LIMIT`` raised for the search."""

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deploy_demo import SPACE_NAME, hub
from gradio_client import Client

HERE = Path(__file__).resolve().parent
BRIEFS = HERE / "demo-sample-briefs.json"
RESULTS = HERE / "demo-sample-search.jsonl"
SAMPLES = HERE / "demo-samples.json"
DRAWS = 10
MIN_PASSES = 9
WORKERS = 4
MARGIN = re.compile(r"margin \*\*(-?\d+(?:\.\d+)?)\*\*")
SEED = re.compile(r"Seed (\d+)\.")
PASS_MARGIN = json.loads((HERE / "capped-reward-protocol.json").read_bytes())["validation"]["pass_margin"]


def frozen_seed(brief_id, draw):
    return int(hashlib.sha256(f"{brief_id}#{draw}".encode()).hexdigest()[:8], 16)


def reading(status):
    """The margin and seed in the Write status line; margin ``None`` for an unfinished or unscored answer."""
    margin, seed = MARGIN.search(status), SEED.search(status)
    if seed is None:
        raise ValueError(f"the status names no seed: {status!r}")
    return (float(margin.group(1)) if margin else None), int(seed.group(1))


def done(stage):
    if not RESULTS.is_file():
        return {}
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["id"], r["draw"], r["replay"]): r for r in rows if r["stage"] == stage}


def answer(client, brief, seed):
    text, status = client.predict(brief["brief"], seed, api_name="/write")
    margin, echoed = reading(status)
    if echoed != seed:
        raise ValueError(f"asked for seed {seed}, the Space ran {echoed}")
    return {"text": text, "status": status, "margin": margin, "passes": margin is not None and margin <= PASS_MARGIN}


def run(stage, jobs, workers):
    api, namespace = hub()
    client = Client(f"{namespace}/{SPACE_NAME}", token=api.token, verbose=False)
    finished = done(stage)
    todo = [(b, d, r) for b, d, r in jobs if (b["id"], d, r) not in finished]

    def one(job):
        brief, draw, replay = job
        seed = frozen_seed(brief["id"], draw)
        row = {
            "stage": stage,
            "id": brief["id"],
            "draw": draw,
            "replay": replay,
            "seed": seed,
            **answer(client, brief, seed),
        }
        with RESULTS.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        sys.stdout.write(f"{brief['id']}#{draw}/{replay}: {row['margin']}\n")
        sys.stdout.flush()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))


def briefs():
    found = {b["id"]: b for b in json.loads(BRIEFS.read_text(encoding="utf-8"))}
    if len(found) != len(json.loads(BRIEFS.read_text(encoding="utf-8"))):
        raise ValueError("duplicate brief ids")
    return found


def screen(draws):
    """Shortlist every brief on its first ``draws`` seeds; a brief screened before keeps its earlier answers."""
    run("screen", [(b, d, 0) for b in briefs().values() for d in range(draws)], WORKERS)
    rows = done("screen")
    for brief_id in briefs():
        margins = [rows[(brief_id, d, 0)]["margin"] for d in range(DRAWS) if (brief_id, d, 0) in rows]
        passes = sum(m is not None and m <= PASS_MARGIN for m in margins)
        sys.stdout.write(f"{passes}/{len(margins)} {brief_id}\n")


def confirm(ids):
    chosen = briefs()
    run("confirm", [(chosen[i], d, r) for i in ids for r in (0, 1) for d in range(DRAWS)], 1)


def freeze(ids):
    chosen, rows = briefs(), done("confirm")
    samples = []
    for brief_id in ids:
        replays = [[rows[(brief_id, d, r)] for d in range(DRAWS)] for r in (0, 1)]
        if [a["text"] for a in replays[0]] != [a["text"] for a in replays[1]]:
            raise ValueError(f"{brief_id}'s two replays differ: its seeds do not reproduce on the Space")
        passes = sum(a["passes"] for a in replays[0])
        if passes < MIN_PASSES:
            raise ValueError(f"{brief_id} passes on {passes} of {DRAWS} seeds, under {MIN_PASSES}")
        samples.append(
            {
                "title": chosen[brief_id]["title"],
                "brief": chosen[brief_id]["brief"],
                "seeds": [a["seed"] for a in replays[0]],
                "margins": [a["margin"] for a in replays[0]],
                "passes": passes,
                "answers": [
                    {"seed": a["seed"], "text": a["text"], "margin": a["margin"], "passes": a["passes"]}
                    for a in replays[0]
                ],
            }
        )
    SAMPLES.write_text(json.dumps({"samples": samples}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps([{k: s[k] for k in ("title", "passes")} for s in samples]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("screen", "confirm", "freeze"))
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--draws", type=int, default=DRAWS, help="for screen: seeds per brief")
    args = parser.parse_args()
    if args.stage != "freeze" and not os.environ.get("HF_TOKEN"):
        raise SystemExit("set HF_TOKEN to a token that can read the private Space")
    if args.stage == "screen":
        screen(args.draws)
    else:
        (confirm if args.stage == "confirm" else freeze)(args.ids)
