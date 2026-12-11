"""Audit human-versus-draft preferences on training briefs using the development detector."""

import argparse
import json
from pathlib import Path

from journal import Journal
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl


def label_pair(row, score):
    a, b = (row["ratings"][side]["score"] for side in ("human", "draft"))
    if row["split"] != "preference" or row["id"] != row["ratings"]["id"] or a < max(7, b):
        raise ValueError("expected an accepted pair from the frozen training screen")
    audit = {"prefer_draft": False, "reason": "critic_preferred_human"}
    if a == b:
        human, draft = score(row["human"]), score(row["rejected"])
        audit.update(human=human, draft=draft, reason="unscored_tie")
        if human["status"] == draft["status"] == "ok":
            audit.update(prefer_draft=draft["score"] < human["score"], reason="scored_tie")
    return {**row, "training_mage": audit}


def audited_pairs(source, rows, *, pilot):
    folder = source.parent / "mage-pairs"
    audit = json.loads((folder / "audit.json").read_bytes())
    target = folder / "pairs.jsonl"
    if audit["input_sha256"] != file_sha256(source) or audit["output_sha256"] != file_sha256(target):
        raise ValueError("the training detector audit disagrees with its source or output")
    labelled = read_jsonl(target)
    if len(labelled) != len(rows) or audit["groups"] != len(rows):
        raise ValueError("the detector comparison must preserve every original training pair")
    for observed, original in zip(labelled, rows, strict=True):
        readings = observed["training_mage"]
        expected = label_pair(
            original, lambda text, r=readings, h=original["human"]: r["human" if text == h else "draft"]
        )
        if observed != expected:
            raise ValueError("detector annotation changed a source pair or preference")
    scored = sum(r["training_mage"]["reason"] == "scored_tie" for r in labelled)
    flipped = sum(r["training_mage"]["prefer_draft"] for r in labelled)
    if (scored, flipped) != (audit["fully_scored_ties"], audit["draft_preferred"]):
        raise ValueError("training detector audit counts changed")
    if scored < (1 if pilot else 24) or (not pilot and not flipped):
        raise ValueError("insufficient usable editorial ties or no changed preference")
    return labelled


def training_scorer(journal):
    import torch  # noqa: PLC0415
    from detectors import DETECTOR_REVISIONS, load_detector  # noqa: PLC0415

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    spec = {
        "revision": DETECTOR_REVISIONS["mage"],
        "source": file_sha256(Path(__file__).with_name("detectors.py")),
        "device": "cpu",
        "torch": torch.__version__,
    }
    scorer = load_detector("mage", "cpu")

    def score(text):
        return journal.compute(
            "mage", {"text": sha256_text(text), "protocol": json_digest(spec)}, lambda: scorer(text)
        )

    return score, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.pairs)
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate training group")
    score, spec = training_scorer(Journal(args.out / "journal"))
    labelled = [label_pair(row, score) for row in rows]
    target = args.out / "pairs.jsonl"
    write_jsonl(target, labelled)
    matched = [r for r in labelled if r["training_mage"]["reason"] == "scored_tie"]
    summary = {
        "input_sha256": file_sha256(args.pairs),
        "output_sha256": file_sha256(target),
        "protocol": spec,
        "groups": len(rows),
        "editorial_ties": sum(r["ratings"]["human"]["score"] == r["ratings"]["draft"]["score"] for r in rows),
        "fully_scored_ties": len(matched),
        "draft_preferred": sum(r["training_mage"]["prefer_draft"] for r in matched),
    }
    write_json(args.out / "audit.json", summary)


if __name__ == "__main__":
    main()
