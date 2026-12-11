"""Batched full-document GPTTrace readings of iteration 17 with a text-hash cache."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from records import file_sha256, json_digest, read_jsonl, sha256_text, write_json
from shade_detector import NORM, PROTOCOL, WEIGHTS, load_gpttrace
from transfer_scoring import content_windows, full_document

WINDOW = 512
IDENTITY = {
    "model": PROTOCOL["detector"],
    "normalizer": NORM,
    "typography": False,
    "weights": WEIGHTS,
    "aggregation": "mean-logit-weighted-by-native-content-tokens",
    "window": WINDOW,
    "overlap": 0,
}


def document_chunks(tokenizer, normalize, text):
    """The native content windows of ``text`` as ``(start, end, input_ids)`` and its content-token count."""
    cleaned = normalize(text)
    if not cleaned.strip():
        return None, 0
    native = tokenizer(cleaned, truncation=False, return_special_tokens_mask=True)
    ids, mask = native["input_ids"], native["special_tokens_mask"]
    positions = [i for i, special in enumerate(mask) if not special]
    if not positions:
        return None, 0
    first, last = positions[0], positions[-1] + 1
    if len(positions) != last - first:
        raise ValueError("unexpected interleaved special tokens")
    capacity = WINDOW - first - (len(ids) - last)
    chunks = [
        (start, end, ids[:first] + ids[first + start : first + end] + ids[last:])
        for start, end in content_windows(len(positions), capacity)
    ]
    return chunks, len(positions)


def score_documents(texts, components, device, rows_per_batch=8):
    """One reading per text, shaped as ``transfer_scoring.full_document``'s; windows of similar length share a batch."""
    tokenizer, normalize, forward = components
    plans = [document_chunks(tokenizer, normalize, text) for text in texts]
    jobs = sorted(
        (
            (len(chunk[2]), doc, index)
            for doc, (chunks, _) in enumerate(plans)
            for index, chunk in enumerate(chunks or [])
        ),
        reverse=True,
    )
    margins = {}
    with torch.inference_mode():
        for offset in range(0, len(jobs), rows_per_batch):
            batch = jobs[offset : offset + rows_per_batch]
            width = batch[0][0]
            ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, (length, doc, index) in enumerate(batch):
                ids[row, :length] = torch.tensor(plans[doc][0][index][2])
                mask[row, :length] = 1
            values = forward({"input_ids": ids.to(device), "attention_mask": mask.to(device)}).float().tolist()
            margins.update({(doc, index): value for (_, doc, index), value in zip(batch, values, strict=True)})
    readings = []
    for doc, (chunks, count) in enumerate(plans):
        if chunks is None:
            readings.append({"status": "too_short", "score": None, "windows": []})
            continue
        windows = []
        for index, (start, end, _) in enumerate(chunks):
            if not math.isfinite(margins[doc, index]):
                break
            windows.append({"start": start, "end": end, "score": margins[doc, index]})
        if len(windows) < len(chunks):
            readings.append({"status": "nonfinite", "score": None, "windows": windows})
        else:
            mean = sum((w["end"] - w["start"]) * w["score"] for w in windows) / count
            readings.append({"status": "ok", "score": mean, "windows": windows})
    return readings


def cached_readings(texts, components, device, journal):
    """Readings of ``texts`` in order, scoring only texts the journal lacks; returns them and the fresh count."""
    keys = [{"text_sha256": sha256_text(text), "protocol": json_digest(IDENTITY)} for text in texts]
    found = [journal.find("gpttrace", key) for key in keys]
    missing, seen = [], set()
    for i, (key, value) in enumerate(zip(keys, found, strict=True)):
        if value is None and key["text_sha256"] not in seen:
            seen.add(key["text_sha256"])
            missing.append(i)
    # A repeated text is scored once; its later copies read the record the first one wrote.
    fresh = dict(zip(missing, score_documents([texts[i] for i in missing], components, device), strict=True))
    readings = [
        journal.compute("gpttrace", key, lambda i=i: fresh[i]) if value is None else value
        for i, (key, value) in enumerate(zip(keys, found, strict=True))
    ]
    return readings, len(fresh)


def parity(answers, folder, device, rows_per_batch):
    """Batched against scalar readings of every scorable answer in ``answers``, with both timings."""
    texts = [row["text"] for row in read_jsonl(answers) if row.get("status") == "ok"]
    components = load_gpttrace(folder, device)
    started = time.monotonic()
    scalar = [full_document(text, "gpttrace", device, components) for text in texts]
    scalar_s = time.monotonic() - started
    started = time.monotonic()
    batched = score_documents(texts, components, device, rows_per_batch)
    batched_s = time.monotonic() - started
    if [r["status"] for r in scalar] != [r["status"] for r in batched] or any(
        [(w["start"], w["end"]) for w in a["windows"]] != [(w["start"], w["end"]) for w in b["windows"]]
        for a, b in zip(scalar, batched, strict=True)
    ):
        raise ValueError("batched windows differ from the scalar reading")
    gaps = [abs(a["score"] - b["score"]) for a, b in zip(scalar, batched, strict=True) if a["status"] == "ok"]
    windows = [len(r["windows"]) for r in scalar]
    return {
        **IDENTITY,
        "answers_sha256": file_sha256(answers),
        "documents": len(texts),
        "windows": sum(windows),
        "multi_window_documents": sum(n > 1 for n in windows),
        "max_abs_score_gap": max(gaps),
        "rows_per_batch": rows_per_batch,
        "scalar_s": scalar_s,
        "batched_s": batched_s,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("answers", type=Path)
    cli.add_argument("detector", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--rows-per-batch", type=int, default=8)
    args = cli.parse_args()
    receipt = parity(args.answers, args.detector, args.device, args.rows_per_batch)
    write_json(args.out, receipt)
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
