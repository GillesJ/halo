"""Qualify the pinned training detector on complete documents before writer updates."""

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

from journal import Journal
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl
from report import rate
from transfer_scoring import full_document, threshold

PROTOCOL = json.loads(Path(__file__).with_name("shade-protocol.json").read_bytes())
NORM = "25776816397bbb8d308b73463b3155d1d5f9e868f14d459f9da4261ac37fa49f"
WEIGHTS = "379b154cadb0fd6a226badd2f745705f49c19461ef150ee6b97fec92e82ba538"
RELEASE_FILES = (
    "normalize.py",
    "README.md",
    *(f"model/{f}" for f in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")),
)


def margin_forward(model):
    """A forward returning the machine-minus-human logit margin of each row of a two-class classifier."""

    def forward(tokens):
        logits = model(**tokens).logits
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError("expected human and machine logits")
        return logits[:, 1] - logits[:, 0]

    return forward


def load_gpttrace(folder, device):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    revision = PROTOCOL["detector"][1]
    normalizer = folder / "normalize.py"
    if file_sha256(normalizer) != NORM or file_sha256(folder / "model/model.safetensors") != WEIGHTS:
        raise ValueError("detector release hashes differ")
    for f in ("model/tokenizer.json", "model/config.json", "model/model.safetensors", "normalize.py"):
        metadata = (folder / ".cache/huggingface/download" / (f + ".metadata")).read_text().splitlines()
        if metadata[0] != revision:
            raise ValueError(f"{f} differs from pinned release")
    normalize = runpy.run_path(str(normalizer))["normalize_text"]
    tok = AutoTokenizer.from_pretrained(folder / "model", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder / "model", local_files_only=True, attn_implementation="eager"
    )
    model.eval().to(device)
    torch.set_float32_matmul_precision("highest")

    return tok, lambda text: normalize(text, typography=False), margin_forward(model)


def parity(components, device):
    import torch  # noqa: PLC0415

    tok, normalize, forward = components
    samples = [
        "A reader watched the light move across the water.",
        "A curly ’ and a suppressed\u200b space.",
        "The river flowed past the old bridge. " * 22,
    ]
    out = []
    for text in samples:
        native = tok(normalize(text), truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            direct = float(forward(native))
        measured = full_document(text, "gpttrace", device, components)
        if len(measured["windows"]) != 1 or abs(direct - measured["score"]) > 1e-5:
            raise ValueError("single-window score differs from release reference")
        out.append({"text_sha256": sha256_text(text), "author_direct": direct, "document_score": measured["score"]})
    long = samples[-1] * 8 + " At last, a distinct final sentence."
    expected = sum(1 - v for v in tok(normalize(long), return_special_tokens_mask=True)["special_tokens_mask"])
    windows = full_document(long, "gpttrace", device, components)["windows"]
    if (
        len(windows) < 2
        or windows[0]["start"]
        or windows[-1]["end"] != expected
        or any(x["end"] != y["start"] for x, y in zip(windows, windows[1:], strict=False))
    ):
        raise ValueError("missing full-document tail")
    return {
        "single_window": out,
        "tail_fixture_content_tokens": expected,
        "window_ranges": [[w["start"], w["end"]] for w in windows],
    }


def audit_summary(rows):
    by_split = {name: [r for r in rows if r["split"] == name] for name in ("calibration", "audit")}
    if len(rows) != len({r["id"] for r in rows}) or [len(v) for v in by_split.values()] != [200, 100]:
        raise ValueError("unexpected control assignments")
    cut = threshold(by_split["calibration"], 0.05)
    result = {}
    for split, records in by_split.items():

        def decisions(group):
            return rate([r["score"] > cut if r["status"] == "ok" else None for r in group])

        genres = sorted({r["genre"] for r in records})
        result[split] = {
            "all": decisions(records),
            "by_genre": {g: decisions([r for r in records if r["genre"] == g]) for g in genres},
            "by_length": {
                str(n): decisions([r for r in records if n <= r["words"] < m])
                for n, m in [(150, 250), (250, 500), (500, 1001)]
            },
        }
    good = [sum(r["status"] == "ok" for r in v) / len(v) for v in by_split.values()]
    audit = by_split["audit"]
    observed = [r["score"] > cut for r in audit if r["status"] == "ok"]
    return {
        "threshold": cut,
        "rule": "flag if score > threshold",
        **result,
        "passed": min(good) >= PROTOCOL["human_coverage_min"]
        and bool(observed)
        and sum(observed) / len(observed) <= PROTOCOL["human_audit_fpr_max"],
    }


def audit(root, device):
    path = root / "splits/human-controls.jsonl"
    digest = file_sha256(path)
    if json.loads((root / "splits/human-controls-manifest.json").read_bytes())["sha256"] != digest:
        raise ValueError("human control membership changed")
    out = root / "gpttrace"
    started = time.monotonic()
    components = load_gpttrace(root / "assets/gpttrace", device)
    identity = {
        "model": PROTOCOL["detector"],
        "normalizer": NORM,
        "typography": False,
        "weights": WEIGHTS,
        "aggregation": "mean-logit-weighted-by-native-content-tokens",
        "window": 512,
        "overlap": 0,
        "source": file_sha256(Path(__file__).with_name("transfer_scoring.py")),
    }
    write_json(out / "parity.json", {**identity, **parity(components, device)})
    journal = Journal(out / "journal")
    scored = []
    for i, row in enumerate(read_jsonl(path), 1):
        key = {"text_sha256": sha256_text(row["text"]), "protocol": json_digest(identity)}
        if row["text_sha256"] != key["text_sha256"] or row["words"] < 150:
            raise ValueError("invalid control content")
        value = journal.compute(
            "full-document", key, lambda r=row: full_document(r["text"], "gpttrace", device, components)
        )
        scored.append(
            {**{k: row[k] for k in ("id", "dataset", "source_id", "split", "genre", "words")}, **key, **value}
        )
        if i % 25 == 0:
            sys.stdout.write(f"scored {i} human documents\n")
            sys.stdout.flush()
    path = out / "human-readings.jsonl"
    write_jsonl(path, scored)
    result = {
        **audit_summary(scored),
        "controls_sha256": digest,
        "readings_sha256": file_sha256(path),
        "elapsed_s": time.monotonic() - started,
        "device": device,
    }
    write_json(out / "human-audit.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    sys.stdout.write(json.dumps(audit(args.root, args.device), indent=2) + "\n")
