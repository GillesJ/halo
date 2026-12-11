import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import prepare
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def release(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    criteria = [
        {
            "name": f"criterion {n}",
            "criteria_description": "actual task description",
            **dict.fromkeys(prepare.SCORE_BANDS, "anchor"),
        }
        for n in range(5)
    ]
    with (source / "benchmark_all.jsonl").open("w") as file:
        for index, language in [(8, "zh"), (0, "en"), (4, "en")]:
            file.write(
                json.dumps(
                    {
                        "index": index,
                        "query": f"Original prompt {index}\n\nSource.",
                        "domain1": f"Domain {index % 6}",
                        "domain2": "Stories",
                        "lang": language,
                        "checklist": criteria,
                    }
                )
                + "\n"
            )
    keys = ["id", "source_id", "domain", "attack", "model", "decoding", "repetition_penalty", "prompt", "generation"]
    with (source / "raid-clean.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(keys)
        writer.writerow(
            ["machine-row", "news-1", "news", "none", "llama-chat", "greedy", "no", "RAID prompt", "UPSTREAM MACHINE"]
        )
        writer.writerow(["news-1", "news-1", "news", "none", "human", "", "", "", "PAIRED HUMAN"])
        writer.writerow(["news-2", "news-2", "news", "none", "human", "", "", "", "Reserved human writing"])
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": 13,
                    "prompt_id": "beemo-generation",
                    "category": "Generation",
                    "prompt": "Beemo prompt",
                    "human_output": "private reference",
                },
                {
                    "id": 17,
                    "prompt_id": "beemo-review",
                    "category": "Rewrite",
                    "prompt": "auxiliary prompt",
                    "human_output": "Audited human text",
                },
            ]
        ),
        source / "beemo.parquet",
    )
    for split, prompt_id in [("train", "beemo-review"), ("test", "beemo-generation")]:
        pq.write_table(pa.table({"prompt_id": [prompt_id]}), source / f"no-robots-{split}.parquet")
    for releases in [prepare.SOURCES, prepare.PARENT_SOURCES]:
        for dataset, release in releases.items():
            file = source / release["filename"]
            monkeypatch.setitem(
                releases, dataset, {**release, "url": file.as_uri(), "sha256": prepare.file_sha256(file)}
            )
    monkeypatch.setattr(prepare, "story_rows", lambda _: [("s1", "s1", "Fiction", {"prompt": "A story brief"})])
    selection = {
        "raid": {"development": ["machine-row"], "holdout": [], "calibration": ["news-2"]},
        "beemo": {"development": [], "holdout": ["13"], "audit": ["17"]},
    }
    ids = tmp_path / "selection.json"
    ids.write_text(json.dumps(selection))
    monkeypatch.setattr(prepare, "SELECTION", ids)
    hashes = {}
    for name, rows in prepare.assemble(source, selection).items():
        file = tmp_path / f"{name}.jsonl"
        prepare.write_jsonl(file, rows)
        hashes[file.name] = prepare.file_sha256(file)
    monkeypatch.setattr(prepare, "FROZEN_SPLIT_SHA256", hashes)
    return tmp_path / "cache", tmp_path / "out"


def test_prepare_joins_native_inputs_and_keeps_frozen_splits(release):
    cache, out = release
    result = prepare.prepare(cache, out)
    assert prepare.prepare(cache, out) == result
    assert result["protocol"] == prepare.PROTOCOL
    files = {path.stem: [json.loads(line) for line in path.read_text().splitlines()] for path in out.glob("*.jsonl")}
    assert all(prepare.file_sha256(out / name) == digest for name, digest in result["files_sha256"].items())
    assert [r["id"] for r in files["smoke"]] == ["raid:news-1", "tellmeastory:s1"]
    assert all(r in files["development"] for r in files["smoke"])
    assert files["development"][-1]["source_split"] == "validation"
    assert all(r["rubric_source"] == "halo-editorial-v1" for r in files["development"])
    assert result["counts"]["holdout"] == {"writingbench": 3, "beemo": 1}
    native = [r for r in files["holdout"] if r["dataset"] == "writingbench"]
    assert [(r["source_id"], r["language"]) for r in native] == [("8", "zh"), ("0", "en"), ("4", "en")]
    example = native[1]
    assert example["prompt"] == "Original prompt 0\n\nSource."
    assert example["source_split"] == "benchmark_all" and example["source_row_id"] == "0"
    assert all(c["9-10"] == "anchor" and c["description"] == "actual task description" for c in example["rubric"])
    assert files["holdout"][-1]["parent_split"] == "test"
    raid = files["smoke"][0]
    assert (raid["source_id"], raid["source_row_id"], raid["prompt"]) == ("news-1", "machine-row", "RAID prompt")
    assert all("text" not in r and "generation" not in r for r in files["development"] + files["holdout"])
    assert [(r["text"], r["split"]) for r in files["controls"]] == [
        ("Reserved human writing", "calibration"),
        ("Audited human text", "audit"),
    ]
    ids = [r["group_id"] for split in ("development", "holdout", "controls") for r in files[split]]
    assert len(set(ids)) == len(ids)
    (out / "smoke.jsonl").write_text("previous work")
    with pytest.raises(FileExistsError, match="different benchmark files"):
        prepare.prepare(cache, out)
    assert (out / "smoke.jsonl").read_text() == "previous work"


def test_prepare_rejects_leaked_source_group(release):
    cache, out = release
    selection = json.loads(prepare.SELECTION.read_bytes())
    selection["raid"]["audit"] = ["news-1"]  # another original row from selected prompt's source
    prepare.SELECTION.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="repeated group"):
        prepare.prepare(cache, out)
    assert not out.exists()


def test_pin_rejects_corrupted_cache_and_download(release):
    cache, out = release
    cache.mkdir()
    file = cache / "raid-clean.csv"
    file.write_text("changed source")
    with pytest.raises(ValueError, match="differs from its pinned source"):
        prepare.prepare(cache, out)
    assert not out.exists()
    source = file.with_name("bad-upstream.csv")
    source.write_text("incomplete download")
    destination = {"filename": "new.csv", "url": source.as_uri(), "sha256": "0" * 64}
    with pytest.raises(ValueError, match="differs from its pinned source"):
        prepare.source_file(cache, destination)
    assert not (cache / "new.csv").exists()


def test_concurrent_first_preparations_accept_the_same_frozen_data(release, monkeypatch):
    cache, out = release
    ready = Barrier(2)
    rename = Path.rename

    def publish(path, target):
        if target == out:
            ready.wait(timeout=20)
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        builds = [pool.submit(prepare.prepare, cache, out) for _ in range(2)]
        assert builds[0].result() == builds[1].result() == json.loads((out / "manifest.json").read_bytes())


def test_changed_assignments_refuse_publication(release):
    cache, out = release
    selection = json.loads(prepare.SELECTION.read_bytes())
    selection["raid"]["development"] = []
    prepare.SELECTION.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="differ from the frozen"):
        prepare.prepare(cache, out)
    assert not out.exists()


def test_frozen_release_membership():
    selection = json.loads(Path(prepare.SELECTION).read_bytes())
    assert set(selection) == {"beemo", "raid"}
    for dataset, roles in selection.items():
        ids = [row for members in roles.values() for row in members]
        assert len(set(ids)) == len(ids)
        assert (len(roles["development"]), len(roles.get("holdout", []))) == (
            (132, 0) if dataset == "raid" else (32, 200)
        )
        assert (len(roles["calibration"]), len(roles["audit"])) == (500, 250)
