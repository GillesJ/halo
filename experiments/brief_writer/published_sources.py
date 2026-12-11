"""Read versioned preference releases. Keep source IDs and the publisher's label direction."""

import csv
import json
from zipfile import ZipFile

import pyarrow.parquet as pq
from prepare import BEEMO_REV, SELECTION, SOURCES
from records import sha256_text, source_file
from transfer import PARENT_REVISION, PARENT_SOURCES

CONTROL = "7f1f0b9abb7552653e71803656ee52d819e36cec"
LIT = "079a36dd2d56185f76cf466a08a05dda146795dd"
LIT_TEST = "21e2739a2bce58bf0bc9317be412e8f33ed8f370"
GOHUMANIZE = "cc066df21227f5fdb73b513c330181f946ce82ef"
XDIR = "dpo_dataset/adversarial_dataset/xsum"
PARQUET = "data/train-00000-of-00001.parquet"
XSUM_FILES = {
    "data/xsum/splits/split.100000.json": "3ac65d3ea88e55ae160425d71fc4fa6ae422613b3966c8150cd30e329459b389",
    "data/xsum/vanilla/xsum.zip": "2d4b23e347c4a30e69f33f02060c9ff00dcaabdd5b3632ac8a1058976a33f7ca",
    f"{XDIR}/llama/adversarial_dpo_dataset.json": "3e00906bf166b74db972383b4b97003ed0051e97b3bf7aa699ca42b8435aa572",
    f"{XDIR}/llama/selected_ids.csv": "3f46e1f0dd2b692f8d792f76f696f7103bff7a70c6ea4a1b3dedeb140c1098e5",
    f"{XDIR}/gemma/adversarial_dpo_dataset.json": "5f8fa88154b14f1bf15dbc7ae3781562b50191587e7ac0014cb098372d42ffd3",
    f"{XDIR}/gemma/selected_ids.csv": "c03c216246c17dd29304c8ff7c03a37272334e2490975c2e067f3bd1fd7bca18",
}


def fetch(root):
    def get(name, url, digest):
        path = root / name
        source_file(path.parent, {"filename": path.name, "url": url, "sha256": digest})

    for name, digest in XSUM_FILES.items():
        host = "media.githubusercontent.com/media" if name.endswith(".zip") else "raw.githubusercontent.com"
        get(f"control_mgt/{name}", f"https://{host}/gpucce/control_mgt/{CONTROL}/{name}", digest)
    for name, rev, digest in (
        ("LitBench-Train", LIT, "b654e9bc8670dd021301490fd5fefd1fdcfb059860c9d37a931a62653687a1bd"),
        ("LitBench-Test", LIT_TEST, "02cfed095f70748ed72cb38f5e5e549238e1cd52c7b627ded6af405a359c6a9d"),
    ):
        get(f"{name}/{PARQUET}", f"https://huggingface.co/datasets/SAA-Lab/{name}/resolve/{rev}/{PARQUET}", digest)
    for name, digest in (
        ("train", "6feb88fb26e4cd2caa7cc7eb9247dec17a42a68924c00d26d955e311241d79a5"),
        ("test", "e8142517c08744d123aa11ad585d0d7b44fb1c384e599b72100d0f656c717f98"),
    ):
        get(
            f"GoHumanize/{name}.jsonl",
            f"https://huggingface.co/datasets/gohumanize/gohumanize-open-humanizer-dataset/resolve/{GOHUMANIZE}/{name}.jsonl",
            digest,
        )
    for release in (SOURCES["beemo"], *PARENT_SOURCES.values()):
        source_file(root / "Beemo", release)


def record(source, rev, key, prompt, chosen, rejected, group_text, **metadata):
    return dict(
        id=f"{source}:{key}",
        dataset=source,
        revision=rev,
        source_id=key,
        source_split="train",
        group_id=sha256_text(" ".join(group_text.casefold().split())),
        group_text=group_text,
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        **metadata,
    )


def pedrotti(root):
    base = root / "control_mgt"
    split = json.loads((base / "data/xsum/splits/split.100000.json").read_bytes())
    train, val, test = (set(split[k]) for k in ("tr", "val", "te"))
    if train & (val | test) or val & test:
        raise ValueError("overlapping XSum partitions")
    with ZipFile(base / "data/xsum/vanilla/xsum.zip") as archive, archive.open("xsum") as stream:
        documents = {r["doc-id"]: (r["title"], r["prompt"]) for r in map(json.loads, stream)}
    held = {documents[k][0].strip().casefold() for k in val | test}
    for family in ("llama", "gemma"):
        folder = base / XDIR / family
        pairs = json.loads((folder / "adversarial_dpo_dataset.json").read_bytes())
        with (folder / "selected_ids.csv").open() as stream:
            for pair, selection in zip(pairs, csv.DictReader(stream), strict=True):
                k = int(selection["identifier"])
                title, prompt = documents[k]
                if k not in train or pair["prompt"] != [{"role": "user", "content": prompt}]:
                    raise ValueError("published XSum preference does not match the official training article")
                if title.strip().casefold() in held:
                    continue
                (chosen,), (rejected,) = pair["chosen"], pair["rejected"]
                if chosen["role"] != "assistant" or rejected["role"] != "assistant":
                    raise ValueError("unexpected XSum response roles")
                yield record(
                    "pedrotti",
                    CONTROL,
                    f"{family}:{k}",
                    prompt,
                    chosen["content"],
                    rejected["content"],
                    title,
                    article_id=k,
                    generator=family,
                    label_source="published_stylometric_preference",
                    genre="article",
                )


def litbench(root):
    for batch in pq.ParquetFile(root / "LitBench-Train" / PARQUET).iter_batches(batch_size=1024):
        for r in batch.to_pylist():
            if (
                max(r["chosen_timestamp"].year, r["rejected_timestamp"].year) >= 2023
                or r["chosen_upvotes"] <= r["rejected_upvotes"]
            ):
                raise ValueError("invalid LitBench training date or preference")
            prompt = r["prompt"].strip()
            key = sha256_text(json.dumps([prompt, r["chosen_story"], r["rejected_story"]], ensure_ascii=False))
            yield record(
                "litbench",
                LIT,
                key,
                prompt,
                r["chosen_story"],
                r["rejected_story"],
                prompt.removeprefix("[WP]").strip(),
                chosen_upvotes=r["chosen_upvotes"],
                rejected_upvotes=r["rejected_upvotes"],
                chosen_timestamp=r["chosen_timestamp"].isoformat(),
                rejected_timestamp=r["rejected_timestamp"].isoformat(),
                label_source="published_reader_votes",
                genre="creative",
            )


def beemo(root, protected):
    assignments = json.loads(SELECTION.read_bytes())["beemo"]
    excluded = {str(k) for ids in assignments.values() for k in ids}
    folder = root / "Beemo"
    parents = {
        s: set(pq.read_table(folder / f"no-robots-{s}.parquet", columns=["prompt_id"])[0].to_pylist())
        for s in ("train", "test")
    }
    if parents["train"] & parents["test"]:
        raise ValueError("overlapping No Robots parent partitions")
    rows = pq.read_table(folder / "beemo.parquet").to_pylist()
    blocked = {r["prompt_id"] for r in rows if str(r["id"]) in excluded} | parents["test"]
    if excluded - {str(r["id"]) for r in rows}:
        raise ValueError("unknown frozen Beemo row")
    for r in rows:
        if r["prompt_id"] in blocked:
            for col in (
                "prompt",
                "model_output",
                "human_output",
                "human_edits",
                "llama-3.1-70b_edits",
                "gpt-4o_edits",
            ):
                if r[col]:
                    protected.check(r[col], insert=True)
    for r in rows:
        if r["prompt_id"] not in blocked:
            if r["prompt_id"] not in parents["train"]:
                raise ValueError("unknown Beemo parent")
            yield record(
                "beemo",
                BEEMO_REV,
                str(r["id"]),
                r["prompt"],
                r["human_edits"],
                r["model_output"],
                r["prompt"],
                parent_id=r["prompt_id"],
                parent_split="train",
                parent_revision=PARENT_REVISION,
                generator=r["model"],
                label_source="derived_expert_edit_over_draft",
                genre=r["category"],
            )
