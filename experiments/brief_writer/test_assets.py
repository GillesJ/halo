import json
import os

import assets
import detectors
import pytest
from records import file_sha256, sha256_text
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


@pytest.fixture
def release(tmp_path, monkeypatch):
    repo, revision = "test/pilot-model", "a" * 40
    root = tmp_path / "volume"
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    payloads = {
        "config.json": '{"model_type":"bert"}',
        "tokenizer_config.json": '{"tokenizer_class":"PreTrainedTokenizerFast","unk_token":"[UNK]"}',
        "tokenizer.json": Tokenizer(WordLevel({"[UNK]": 0, "test": 1}, unk_token="[UNK]")).to_str(),
        "model.safetensors.index.json": json.dumps({"weight_map": {"a": first, "b": second}}),
        first: "a" * (1024 * 1024 + 1),
        second: "same",
    }
    data = {"smoke.jsonl": '{"id":1}\n', "manifest.json": '{"protocol":"fixture"}\n'}
    upstream = tmp_path / "reference.txt"
    upstream.write_text("official source")
    references = {
        "sources/reference.txt": {"filename": upstream.name, "url": upstream.as_uri(), "sha256": file_sha256(upstream)}
    }
    monkeypatch.setattr(assets, "MODEL_REVISIONS", {repo: revision})
    monkeypatch.setattr(assets, "MODEL_SHA256", {repo: {k: sha256_text(v) for k, v in payloads.items()}})
    monkeypatch.setattr(assets, "REFERENCES", references)
    monkeypatch.setattr(assets, "DATA_SHA256", {k: sha256_text(v) for k, v in data.items()})
    calls = []

    def download(model, name, *, cache_dir, revision, token, force_download):
        assert model == repo and revision == "a" * 40 and token is False
        assert cache_dir == root / "hf/hub"
        calls.append((name, force_download))
        target = root / assets.snapshot_path(model) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        blob = target.parents[2] / "blobs" / sha256_text(payloads[name])
        blob.parent.mkdir(exist_ok=True)
        blob.write_text(payloads[name])
        if not target.is_symlink():
            target.symlink_to(os.path.relpath(blob, target.parent))
        return str(target)

    def prepare_data(cache, out):
        assert (cache / "reference.txt").read_text() == "official source"
        calls.append(("dataset", False))
        out.mkdir()
        for name, value in data.items():
            (out / name).write_text(value)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    monkeypatch.setattr(assets, "prepare", prepare_data)
    return root, repo, calls


def test_offline_probe_and_idempotent_warm_preparation(release, monkeypatch):
    root, repo, calls = release
    ready = assets.prepare_assets(root)
    assert len(calls) == len(assets.MODEL_SHA256[repo]) + 1
    assert ready == json.loads((root / "ready.json").read_bytes())
    assert all((root / assets.snapshot_path(repo) / name).is_symlink() for name in assets.MODEL_SHA256[repo])
    assert assets.verify_assets(root, full_hash=True) == ready
    calls.clear()
    monkeypatch.setattr(assets, "probe_models", lambda _: None)
    original_hash = assets.file_sha256

    def small_files_only(path):
        assert path.stat().st_size < 1024 * 1024, "warm verification reread a weight shard"
        return original_hash(path)

    monkeypatch.setattr(assets, "file_sha256", small_files_only)
    assert assets.prepare_assets(root) == assets.verify_assets(root) == ready
    assert calls == []


def test_repair_only_missing_and_corrupt_files_and_reject_changed_pins(release, monkeypatch):
    root, repo, calls = release
    monkeypatch.setattr(assets, "probe_models", lambda _: None)
    assets.prepare_assets(root)
    calls.clear()
    shard = root / assets.snapshot_path(repo) / "model-00002-of-00002.safetensors"
    shard.unlink()
    with pytest.raises(FileNotFoundError):
        assets.verify_assets(root)
    assets.prepare_assets(root)
    assert calls == [(shard.name, False)]
    calls.clear()
    timestamp = shard.stat().st_mtime_ns
    shard.write_text("bad!")
    os.utime(shard, ns=(timestamp, timestamp))
    with pytest.raises(ValueError, match="SHA-256"):
        assets.verify_assets(root)
    assets.prepare_assets(root)
    assert calls == [(shard.name, True)] and shard.read_text() == "same"
    (root / "data-v3/smoke.jsonl").unlink()
    calls.clear()
    assets.prepare_assets(root)
    assert calls == [("dataset", False)]
    monkeypatch.setitem(assets.MODEL_REVISIONS, repo, "b" * 40)
    with pytest.raises(ValueError, match="pins"):
        assets.verify_assets(root)


def test_cpu_interruption_keeps_the_verified_shard_before_the_ready_receipt(release, monkeypatch):
    root, _, calls = release
    monkeypatch.setattr(assets, "probe_models", lambda _: None)

    def interrupt():
        assert not (root / "ready.json").exists()
        raise RuntimeError("interrupted after shard commit")

    with pytest.raises(RuntimeError, match="after shard commit"):
        assets.prepare_assets(root, commit=interrupt)
    downloaded = [name for name, _ in calls]
    assert downloaded[-1] == "model-00001-of-00002.safetensors"
    calls.clear()
    commits = []
    assets.prepare_assets(root, commit=lambda: commits.append(calls[-1][0]))
    assert commits == ["model-00002-of-00002.safetensors"]
    assert not set(downloaded).intersection(name for name, _ in calls)
    assert assets.verify_assets(root)


def test_offline_verification_accepts_remounted_files_with_identical_bytes(release, monkeypatch):
    root, repo, _ = release
    monkeypatch.setattr(assets, "probe_models", lambda _: None)
    ready = assets.prepare_assets(root)
    name = assets.snapshot_path(repo) / "model-00001-of-00002.safetensors"
    stamp = ready["files"][str(name)]["mtime_ns"] + 1_000_000_000
    os.utime(root / name, ns=(stamp, stamp))
    assert assets.verify_assets(root) == ready
    (root / name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        assets.verify_assets(root)


def test_index_requires_every_shard_before_publishing_receipt(release, monkeypatch):
    root, repo, _ = release
    monkeypatch.delitem(assets.MODEL_SHA256[repo], "model-00002-of-00002.safetensors")
    with pytest.raises(ValueError, match="required shards"):
        assets.prepare_assets(root)
    assert not (root / "ready.json").exists()


def test_recovered_hub_pointer_with_bad_bytes_refetches_only_its_blob(release, monkeypatch):
    root, repo, calls = release
    monkeypatch.setattr(assets, "probe_models", lambda _: None)
    original_download = assets.hf_hub_download
    shard = "model-00002-of-00002.safetensors"

    def stale_blob(model, name, **options):
        location = original_download(model, name, **options)
        if name == shard and not options["force_download"]:
            (root / assets.snapshot_path(repo) / name).write_text("bad!")
        return location

    monkeypatch.setattr(assets, "hf_hub_download", stale_blob)
    assets.prepare_assets(root)
    assert [name for name, force in calls if force] == [shard]
    assert assets.verify_assets(root, full_hash=True)["models"] == {repo: assets.MODEL_REVISIONS[repo]}


def test_mage_reuses_cpu_receipt_and_rechecks_changed_weight(tmp_path, monkeypatch):
    cache = tmp_path / "hf/hub"
    weight = cache / "models--yaful--MAGE/snapshots/pin/pytorch_model.bin"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fixture")
    digest = file_sha256(weight)
    monkeypatch.setattr(detectors, "MAGE_WEIGHT_SHA256", digest)
    record = {str(weight.relative_to(tmp_path)): detectors.file_stamp(weight, digest)}
    (tmp_path / "ready.json").write_text(json.dumps({"files": record}))
    mounted = tmp_path / "mount"
    mounted.symlink_to(tmp_path, target_is_directory=True)
    with monkeypatch.context() as patch:
        patch.setattr(detectors, "_verify_weights", lambda *_: pytest.fail("warm MAGE weights were read twice"))
        detectors._verify_mage_weights(mounted / "hf/hub", weight)
    weight.write_bytes(b"changed weight")
    with pytest.raises(ValueError, match="released checkpoint"):
        detectors._verify_mage_weights(cache, weight)
