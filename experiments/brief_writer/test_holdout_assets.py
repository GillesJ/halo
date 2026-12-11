import hashlib
import json
from pathlib import Path

import pytest
from detectors import DETECTOR_REVISIONS
from holdout_assets import SOURCE_REVISION, entries, fetch, prepare


def test_holdout_assets_match_registered_models():
    pins = json.loads(Path(__file__).with_name("holdout-assets.json").read_bytes())
    registered = DETECTOR_REVISIONS["conpara"] | DETECTOR_REVISIONS["binoculars"]
    assert {repo: spec["revision"] for repo, spec in pins.items()} == {
        repo: pin for repo, pin in registered.items() if not (repo.endswith(" (source)") or "Binoculars" in repo)
    }
    assert registered["SES-Lab-OTH/deberta-conpara (source)"] == SOURCE_REVISION
    assert len(list(entries(pins))) == 21


def test_fetch_reuses_verified_bytes_and_rejects_bad_download(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"frozen")
    entry = (Path("snapshot/weight"), source.as_uri(), hashlib.sha256(b"frozen").hexdigest())
    fetch(tmp_path, entry)
    source.unlink()
    fetch(tmp_path, entry)
    source.write_bytes(b"bad")
    target = tmp_path / entry[0]
    target.write_bytes(b"old")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(tmp_path, entry)
    assert target.read_bytes() == b"old"
    assert list(target.parent.iterdir()) == [target]


def test_prepare_detects_missing_index_shard(tmp_path, monkeypatch):
    spec = {"revision": "abc", "files": {"model.safetensors.index.json": "digest"}}
    path = tmp_path / "models--me--model/snapshots/abc"
    path.mkdir(parents=True)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "shard.safetensors"}}))
    monkeypatch.setattr("holdout_assets.fetch", lambda *args: None)
    with pytest.raises(ValueError, match="shard"):
        prepare(tmp_path, {"me/model": spec})
