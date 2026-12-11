"""Populate the offline ConPara and Binoculars snapshots used by the frozen holdout."""

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

NORMALIZER = "src/unicode_preprocessing_v2.py"
SOURCE_REVISION = "b6388ca8b95b75c057f5e6dfa3ee5b7c3f92eced"
SOURCE_SHA256 = "b93a6c43cb061d833d1f0cfca3d0e2f5000672e4a214740a34be75c4386384be"


def entries(releases):
    for repo, release in releases.items():
        pin = release["revision"]
        for name, digest in release["files"].items():
            path = Path("models--" + repo.replace("/", "--"), "snapshots", pin, name)
            yield path, f"https://huggingface.co/{repo}/resolve/{pin}/{name}", digest
    path = Path("brief-writer-detectors", SOURCE_SHA256, Path(NORMALIZER).name)
    source = f"https://raw.githubusercontent.com/SES-Lab-OTH/deberta-conpara/{SOURCE_REVISION}/{NORMALIZER}"
    yield path, source, SOURCE_SHA256


def fetch(root, entry):
    relative, url, expected = entry
    path = root / relative
    if path.is_file():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=180) as source:
                while data := source.read(8 * 1024 * 1024):
                    tmp.write(data)
                    digest.update(data)
            if digest.hexdigest() != expected:
                raise ValueError(f"{relative} differs from its pinned SHA-256")
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    sys.stdout.write(f"Verified {relative} ({path.stat().st_size} bytes)\n")
    sys.stdout.flush()


def prepare(root, releases):
    root = Path(root)
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(lambda item: fetch(root, item), entries(releases)))
    for repo, release in releases.items():
        if "model.safetensors.index.json" in release["files"]:
            folder = root / ("models--" + repo.replace("/", "--")) / "snapshots" / release["revision"]
            shards = set(json.loads((folder / "model.safetensors.index.json").read_bytes())["weight_map"].values())
            if not shards or shards != {name for name in release["files"] if name.endswith(".safetensors")}:
                raise ValueError(f"{repo}: shard set differs from its weight index")


if __name__ == "__main__":
    prepare(sys.argv[1], json.loads(Path(__file__).with_name("holdout-assets.json").read_bytes()))
