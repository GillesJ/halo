"""Match Beemo prompts to the original No Robots train and test splits."""

from records import source_file

PARENT_DATASET = "HuggingFaceH4/no_robots"
PARENT_REVISION = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
PARENT_SOURCES = {
    f"no_robots_{split}": {
        "filename": f"no-robots-{split}.parquet",
        "revision": PARENT_REVISION,
        "sha256": digest,
        "url": f"https://huggingface.co/datasets/{PARENT_DATASET}/resolve/{PARENT_REVISION}/data/{split}-00000-of-00001.parquet",
    }
    for split, digest in (
        ("train", "76d64120a2ab20eb85d6b22bdced5b1ec638a6213a97004741006745c92489ef"),
        ("test", "60707b2636a46e37bb0c1e9ca263a18553f430317b7a53c691676d6a492fc0f2"),
    )
}


def beemo_rows(path, roles, cache):
    """Yield the frozen rows and require every No Robots test prompt in Beemo to remain in holdout."""
    import pyarrow.parquet as pq  # noqa: PLC0415 -- only dataset preparation reads Parquet

    partitions = {}
    for split in ("train", "test"):
        parent = source_file(cache, PARENT_SOURCES[f"no_robots_{split}"])
        for prompt_id in pq.read_table(parent, columns=["prompt_id"])["prompt_id"].to_pylist():
            if partitions.setdefault(prompt_id, split) != split:
                raise ValueError(f"No Robots prompt {prompt_id} occurs in both splits")

    table = pq.read_table(path, columns=["id", "prompt_id", "prompt", "category", "human_output"])
    for row in table.to_pylist():
        row_id, prompt_id = str(row["id"]), row["prompt_id"]
        split = partitions.get(prompt_id)
        if split is None:
            raise ValueError(f"Beemo row {row_id} has no No Robots parent")
        role = roles.get(row_id)
        if (split == "test") != (role == "holdout"):
            raise ValueError(f"Beemo row {row_id} from No Robots/{split} cannot have assignment {role!r}")
        if role is None:
            continue
        payload = {"text": row["human_output"]} if role in ("calibration", "audit") else {"prompt": row["prompt"]}
        payload.update(
            parent_dataset=PARENT_DATASET,
            parent_split=split,
            parent_revision=PARENT_REVISION,
            parent_id=prompt_id,
        )
        yield row_id, prompt_id, row["category"], payload
