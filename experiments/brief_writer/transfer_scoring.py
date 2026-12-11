"""Full-document detector calibration and scoring for the transfer comparison."""

import math
from pathlib import Path

from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json, write_jsonl
from splits import FROZEN_SPLIT_SHA256


def content_windows(count, capacity):
    if count <= 0 or capacity < 3:
        raise ValueError("invalid native content window")
    start = 0
    while start < count:
        end = min(start + capacity, count)
        if count - end == 1:
            end -= 1
        yield start, end
        start = end


def full_document(text, name, device, components):
    import torch  # noqa: PLC0415

    tokenizer, normalize, forward = components
    cleaned = normalize(text)
    if not cleaned.strip() or (name == "conpara" and len(text.split()) < 25):
        return {"status": "too_short", "score": None, "windows": []}
    native = tokenizer(cleaned, truncation=False, return_special_tokens_mask=True)
    mask = native["special_tokens_mask"]
    ids = native["input_ids"]
    positions = [i for i, special in enumerate(mask) if not special]
    if len(positions) < (2 if name == "binoculars" else 1):
        return {"status": "too_short", "score": None, "windows": []}
    first, last = positions[0], positions[-1] + 1
    if len(positions) != last - first:
        raise ValueError("unexpected interleaved special tokens")
    windows = []
    with torch.inference_mode():
        for start, end in content_windows(len(positions), 512 - first - (len(ids) - last)):
            chunk = ids[:first] + ids[first + start : first + end] + ids[last:]
            tokens = torch.tensor([chunk], device=device)
            value = float(forward({"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}))
            if not math.isfinite(value):
                return {"status": "nonfinite", "score": None, "windows": windows}
            windows.append({"start": start, "end": end, "score": value})
    mean = sum((w["end"] - w["start"]) * w["score"] for w in windows) / len(positions)
    return {"status": "ok", "score": mean, "windows": windows}


def threshold(rows, fpr):
    values = sorted(r["score"] for r in rows if r["status"] == "ok")
    if len(values) < math.ceil(1 / fpr):
        raise ValueError("too few human calibration readings")
    # Flag strictly above the order statistic. Ties cannot inflate calibration FPR.
    return values[math.ceil((1 - fpr) * len(values)) - 1]


def score(root, name, panel, commit):
    import torch  # noqa: PLC0415
    from detectors import DETECTOR_REVISIONS, _binoculars, _conpara  # noqa: PLC0415
    from journal import Journal  # noqa: PLC0415

    loaders = {"binoculars": _binoculars, "conpara": _conpara}
    torch.set_float32_matmul_precision("highest")
    src = Path("/mnt/assets/data-v3/controls.jsonl") if panel == "controls" else root / panel / "answers.jsonl"
    if panel == "controls" and file_sha256(src) != FROZEN_SPLIT_SHA256["controls.jsonl"]:
        raise ValueError("incorrect controls")
    rows = read_jsonl(src)
    components = loaders[name](Path("/mnt/assets/hf/hub"), "cuda")
    directory = root / panel / name
    journal = Journal(directory / "journal")
    spec = json_digest(
        [DETECTOR_REVISIONS[name], file_sha256(Path(__file__)), file_sha256(Path(__file__).with_name("detectors.py"))]
    )
    scored = []
    for i, row in enumerate(rows):
        text = row["text"]
        key = {"text": sha256_text(text), "protocol": spec, "name": name}
        reading = journal.compute(name, key, lambda t=text: full_document(t, name, "cuda", components))
        scored.append(
            {
                **{k: row[k] for k in ("id", "group_id", "dataset", "source_id", "split", "seed") if k in row},
                **key,
                **reading,
            }
        )
        if i % 100 == 99:
            commit()
    write_jsonl(directory / "readings.jsonl", scored)
    if panel == "controls":
        calibration = [r for r in scored if r["split"] == "calibration"]
        audit = [r for r in scored if r["split"] == "audit"]
        if len(calibration) != 1000 or len(audit) != 500:
            raise ValueError("wrong control split")
        thresholds = {}
        for rate in (0.05, 0.01):
            cut = threshold(calibration, rate)
            thresholds[str(rate)] = {
                "cut": cut,
                "audit_scored": sum(r["status"] == "ok" for r in audit),
                "audit_flags": sum(r["status"] == "ok" and r["score"] > cut for r in audit),
            }
        write_json(
            directory / "thresholds.json", {"protocol": spec, "input_sha256": file_sha256(src), "levels": thresholds}
        )
    commit()
    return {"rows": len(scored), "sha256": file_sha256(directory / "readings.jsonl")}
