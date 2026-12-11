"""Build the Inkling human-reference and preference prompt partitions from pinned public releases."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from splits import FROZEN_SPLIT_SHA256

DOLLY = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
OASST = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
FILES = {
    "inkling-dolly.jsonl": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    "inkling-oasst-train.parquet": "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
}
GENRES = {
    "creative": r"\b(story|stories|fiction|scene|poem|poetry|dialogue|fairy tale|screenplay|monologue|fable|limerick|sonnet|bedtime)\b",
    "copy": r"\b(copywriting|promotion|promotional|advertisement|advertising|marketing|ad copy|pitch|product description|press release|newsletter|email|letter|speech|fundrais\w*|slogan)\b",
    "article": r"\b(article|blog|editorial|essay|opinion piece|column|review|travel guide|magazine|post about|biography)\b",
}
DISALLOWED = re.compile(
    r"as an ai|as a language model|<\|\w+\|>|\[insert |lorem ipsum|ignore (all |the )?previous instructions", re.I
)


EXCLUDE = re.compile(
    r"\b(exploit|vulnerability|malware|weapon|bomb|hack|tax|medical advice|diagnos\w*|"
    r"lyrics|radiohead|suicide|programming|typescript|javascript|python|html|sql|"
    r"code snippet|sexual|in the style of|song by|twitter files)\b",
    re.I,
)
DIRECT = re.compile(
    r"\b(write|writing|draft|compose|create|craft|tell|generate|give|produce|imagine|make|prepare|invent|share|want|need)\b",
    re.I,
)
PREFACE = re.compile(
    r"^(sure[,.!]|of course[,.!]|i assume you mean|as an ai|here(?:'s| is) (?:a|an) (?:story|poem|letter))", re.I
)


def references(cache):
    for i, row in enumerate(read_jsonl(cache / "inkling-dolly.jsonl")):
        prompt, context = row["instruction"].strip(), row["context"].strip()
        if row["category"] not in {"creative_writing", "open_qa", "general_qa", "summarization", "brainstorming"}:
            continue
        yield "databricks/databricks-dolly-15k", DOLLY, str(i), "CC-BY-SA-3.0", prompt, context, row["response"]
    messages = pq.read_table(cache / "inkling-oasst-train.parquet").to_pylist()
    prompts = {m["message_id"]: m["text"] for m in messages if m["parent_id"] is None and eligible(m)}
    for m in messages:
        if m["role"] == "assistant" and m["rank"] == 0 and eligible(m) and m["parent_id"] in prompts:
            yield "OpenAssistant/oasst1", OASST, m["message_id"], "Apache-2.0", prompts[m["parent_id"]], "", m["text"]


def eligible(message):
    return message["lang"] == "en" and message["review_result"] and not message["synthetic"] and not message["deleted"]


class Overlap:
    """Compare prompts and targets with protected text and previously selected groups."""

    def __init__(self):
        self.exact = set()
        self.index = defaultdict(list)
        self.sizes = []

    def check(self, text, *, insert=False):
        words = re.findall(r"\w+", re.sub(r"\d+", " number ", text.casefold()))
        key = " ".join(words)
        grams = set(zip(words, words[1:], words[2:], words[3:], words[4:], strict=False))
        if insert:
            if key not in self.exact:
                self.exact.add(key)
                for gram in grams:
                    self.index[gram].append(len(self.sizes))
                self.sizes.append(len(grams))
            return False
        if key in self.exact:
            return True
        hits = Counter(i for gram in grams for i in self.index.get(gram, ()))
        return any(5 * n >= 4 * (len(grams) + self.sizes[i] - n) for i, n in hits.items())


def benchmark_overlap(benchmark):
    overlap = Overlap()
    for name in ("development", "holdout", "controls", "ifeval-full"):
        path = benchmark / f"{name}.jsonl"
        expected = FROZEN_SPLIT_SHA256.get(
            path.name, "fd0c55aacc2ee9ebe4bec6cf24694cb385d87a0703decaac808bfc2fbdf54384"
        )
        if file_sha256(path) != expected:
            raise ValueError(f"benchmark hash mismatch for {name}")
        for row in read_jsonl(path):
            overlap.check(row.get("prompt") or row["text"], insert=True)
    return overlap


def build(cache, benchmark, out, *, count=256, reserve=96, seed=17):
    for file, digest in FILES.items():
        if file_sha256(cache / file) != digest:
            raise ValueError(f"source hash mismatch for {file}")
    overlap = benchmark_overlap(benchmark)
    candidates = []
    for dataset, rev, source_id, license_id, instruction, context, answer in references(cache):
        prompt = instruction + ("\n\n" + context if context else "")
        if not (90 <= len(answer.split()) <= 620 and len(instruction.split()) >= 4 and len(prompt.split()) <= 360):
            continue
        if DISALLOWED.search(prompt) or DISALLOWED.search(answer) or EXCLUDE.search(prompt) or PREFACE.search(answer):
            continue
        if answer.strip().endswith((":", "...")) or len(set(answer.lower().split())) < 40:
            continue
        genre = next((g for g, pattern in GENRES.items() if re.search(pattern, instruction, re.I)), "explanatory")
        if genre != "explanatory" and not DIRECT.search(instruction):
            continue
        if genre == "explanatory" and not re.search(
            r"explain|describ|summari|how |why |overview|outline", instruction, re.I
        ):
            continue
        uid = f"{dataset}:{source_id}"
        candidates.append(
            {
                "id": uid,
                "dataset": dataset,
                "revision": rev,
                "source_id": source_id,
                "group_id": uid,
                "genre": genre,
                "license": license_id,
                "source_split": "train",
                "prompt": prompt,
                "human": answer.strip(),
            }
        )
    buckets = defaultdict(list)
    for row in sorted(candidates, key=lambda x: sha256_text(f"{seed}/{x['id']}")):
        if any(overlap.check(row[k]) for k in ("prompt", "human")):
            continue
        for k in ("prompt", "human"):
            overlap.check(row[k], insert=True)
        buckets[row["genre"]].append(row)
    sizes = {k: len(v) for k, v in buckets.items()}
    arms = {"sft": [], "preference": []}
    while len(arms["sft"]) < count:
        before = len(arms["sft"])
        for genre in (*GENRES, "explanatory"):
            if len(buckets[genre]) >= 2 and len(arms["sft"]) < count:
                for rows in arms.values():
                    rows.append(buckets[genre].pop())
        if len(arms["sft"]) == before:
            raise ValueError(f"insufficient paired groups: {sizes}")
    while len(arms["preference"]) < count + reserve:
        before = len(arms["preference"])
        for genre in (*GENRES, "explanatory"):
            if buckets[genre] and len(arms["preference"]) < count + reserve:
                arms["preference"].append(buckets[genre].pop())
        if len(arms["preference"]) == before:
            raise ValueError(f"insufficient reserve: {sizes}")
    for name, rows in arms.items():
        write_jsonl(out / f"{name}.jsonl", [dict(r, split=name) for r in rows])
    summary = {
        "eligible": sizes,
        "seed": seed,
        "primary_pairs": count,
        "reserve": reserve,
        "files": FILES,
        "counts": {n: dict(Counter(r["genre"] for r in rows[:count])) for n, rows in arms.items()},
        "digests": {n: file_sha256(out / f"{n}.jsonl") for n in arms},
    }
    write_json(out / "manifest.json", summary)
    print(summary)  # noqa: T201 -- command-line report


def extend_preference(cache, benchmark, out):
    with TemporaryDirectory() as tmp:
        expanded = Path(tmp)
        build(cache, benchmark, expanded, reserve=352)
        initial = read_jsonl(out / "preference.jsonl")
        rows = read_jsonl(expanded / "preference.jsonl")
        if (
            len(initial) != 352
            or len(rows) != 608
            or rows[:352] != initial
            or file_sha256(out / "sft.jsonl") != file_sha256(expanded / "sft.jsonl")
        ):
            raise ValueError("the reserve expansion must preserve the initial training groups")
        write_jsonl(out / "extra-preference.jsonl", rows[352:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "benchmark", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--extend-preference", action="store_true", help="append the prespecified 256 disjoint reserve briefs"
    )
    args = parser.parse_args()
    (extend_preference if args.extend_preference else build)(args.cache, args.benchmark, args.out)
