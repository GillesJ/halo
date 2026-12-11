"""Warm the frozen writing pilot cache on CPU and verify it offline before inference."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from critic import CRITIC, TEMPLATE
from critic import REVISION as CRITIC_REVISION
from detectors import DETECTOR_REVISIONS, MAGE_CLEANER_PATH, MAGE_CLEANER_SHA256, MAGE_WEIGHT_SHA256, file_stamp
from huggingface_hub import hf_hub_download
from journal import host_lock
from prepare import FROZEN_SPLIT_SHA256, PARENT_SOURCES, PROTOCOL, SOURCES, STORY_SOURCES, prepare
from records import atomic_writer, file_sha256, source_file
from writer_release import BASE as WRITER
from writer_release import REVISION as WRITER_REVISION
from writer_release import SHA256 as WRITER_SHA256

MODEL_REVISIONS = {
    WRITER: WRITER_REVISION,
    "yaful/MAGE": DETECTOR_REVISIONS["mage"]["yaful/MAGE"],
    CRITIC: CRITIC_REVISION,
}
# Public snapshot contents required by the three inference loaders, including all indexed shards.
MODEL_SHA256 = {
    WRITER: WRITER_SHA256,
    "yaful/MAGE": {
        "config.json": "81eeb8706ba6150c1472434974882e5ec5daf6bf54977cff86fb66062f0d0ad2",
        "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
        "pytorch_model.bin": MAGE_WEIGHT_SHA256,
        "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
        "tokenizer.json": "5e158a6340357dc1ce64d776ac6618e6645909e28604d87619dd9c92a7e1a623",
        "tokenizer_config.json": "4e95efbbb4595f9a11496fe8b3bd2c0cdfab422ff990373d3799780ddc6e1e6c",
        "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
    },
    CRITIC: {
        "config.json": "45e3630a757e2272eeed91c4df66fd5dc32224114544770762581c83beafb917",
        "generation_config.json": "ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
        "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        "model-00001-of-00004.safetensors": "2679fb6e8907d67fecc1f04140d3fc643ffa3c2589b5cc0255fc6ee45cd19c94",
        "model-00002-of-00004.safetensors": "c6215cded738defb308735d718709f5fbba4aa1ec971767c3b654dfa79d37a59",
        "model-00003-of-00004.safetensors": "5527f9b844edf3e050b79945d344c3e6a9e4d6437ae8598bacafd5c033ccbaff",
        "model-00004-of-00004.safetensors": "afb6db72327120ad08f7e350e8a8f02b7002b40431174c3ddddd16185220dbad",
        "model.safetensors.index.json": "998a078123ffc97763690de7f2a677eb89168af5eaf8a5e12e6bc24d18e25bdb",
        "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
        "tokenizer.json": "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
        "tokenizer_config.json": "4ae5f1c96b416a9e6aec85215c7093ba0d8d7bb6660cc624ae2fc32c9e590828",
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    },
}
DATA_SHA256 = {
    **FROZEN_SPLIT_SHA256,
    "manifest.json": "404efd55cc5726f27f8eeeb0bfd523ded7ef276d15f21e227ae460117ee65774",
}
CLEANER = {
    "filename": Path(MAGE_CLEANER_PATH).name,
    "revision": DETECTOR_REVISIONS["mage"]["yafuly/MAGE"],
    "url": f"https://raw.githubusercontent.com/yafuly/MAGE/{DETECTOR_REVISIONS['mage']['yafuly/MAGE']}/{MAGE_CLEANER_PATH}",
    "sha256": MAGE_CLEANER_SHA256,
}
REFERENCES = {
    f"sources/{spec['filename']}": spec
    for spec in (*SOURCES.values(), *STORY_SOURCES.values(), *PARENT_SOURCES.values(), TEMPLATE)
} | {f"hf/hub/brief-writer-detectors/{MAGE_CLEANER_SHA256}/{CLEANER['filename']}": CLEANER}


def snapshot_path(repo):
    return Path("hf/hub") / ("models--" + repo.replace("/", "--")) / "snapshots" / MODEL_REVISIONS[repo]


def expected_files():
    return (
        {
            str(snapshot_path(repo) / name): digest
            for repo, files in MODEL_SHA256.items()
            for name, digest in files.items()
        }
        | {f"data-v3/{name}": digest for name, digest in DATA_SHA256.items()}
        | {name: release["sha256"] for name, release in REFERENCES.items()}
    )


def verify_shards(root):
    for repo, files in MODEL_SHA256.items():
        if "pytorch_model.bin" in files:
            continue
        index = "model.safetensors.index.json"
        if index not in files:
            raise ValueError(f"{repo}: missing required safetensors index")
        weight_map = json.loads((root / snapshot_path(repo) / index).read_bytes())["weight_map"]
        expected = {name for name in files if name.endswith(".safetensors")}
        if not weight_map or set(weight_map.values()) != expected:
            raise ValueError(f"{repo}: required shards differ from the pinned weight index")


def probe_models(root):
    env = {
        **os.environ,
        "HF_HOME": str(root / "hf"),
        "HF_HUB_CACHE": str(root / "hf/hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    probe = """
import json
import sys
from transformers import AutoConfig, AutoTokenizer
for repo, revision in json.loads(sys.argv[1]).items():
    options = dict(revision=revision, local_files_only=True, trust_remote_code=False)
    AutoConfig.from_pretrained(repo, **options)
    tokenizer = AutoTokenizer.from_pretrained(repo, **options)
    if not tokenizer.encode("A short writing prompt", add_special_tokens=False):
        raise ValueError(f"{repo}: empty tokenizer output")
    if repo in sys.argv[2:]:
        tokenizer.apply_chat_template([{"role": "user", "content": "Write one sentence."}], add_generation_prompt=True)
"""
    subprocess.run([sys.executable, "-c", probe, json.dumps(MODEL_REVISIONS), WRITER, CRITIC], env=env, check=True)


def verify_assets(root, *, full_hash=False):
    """Check the CPU receipt and probe all tokenizers offline. A full hash rereads every byte."""
    root = Path(root).resolve()
    ready = json.loads((root / "ready.json").read_bytes())
    expected = expected_files()
    if (
        not isinstance(ready, dict)
        or ready.get("protocol") != PROTOCOL
        or ready.get("models") != MODEL_REVISIONS
        or ready.get("sources") != REFERENCES
        or not isinstance(ready.get("files"), dict)
        or ready["files"].keys() != expected.keys()
    ):
        raise ValueError("the asset receipt differs from the pilot pins. Run CPU preparation")
    for name, digest in expected.items():
        path = root / name
        stamp = file_stamp(path, digest)
        if (full_hash or stamp["size"] < 1024 * 1024 or stamp != ready["files"][name]) and file_sha256(path) != digest:
            raise ValueError(f"{name} differs from its pinned SHA-256")
    verify_shards(root)
    probe_models(root)
    return ready


def _is_verified(path, expected, prior):
    if not path.is_file():
        return False
    stamp = file_stamp(path, expected)
    if stamp["size"] >= 1024 * 1024 and stamp == prior:
        return True
    return file_sha256(path) == expected


def prepare_assets(root, *, commit=None):
    """Download only missing or damaged pilot files and publish the verified receipt atomically."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with host_lock(root):
        ready_path = root / "ready.json"
        try:
            receipt = json.loads(ready_path.read_bytes())
        except (FileNotFoundError, ValueError):
            receipt = None
        existing = receipt["files"] if isinstance(receipt, dict) and isinstance(receipt.get("files"), dict) else {}
        for repo, files in MODEL_SHA256.items():
            for name, digest in files.items():
                rel = snapshot_path(repo) / name
                dest = root / rel
                if _is_verified(dest, digest, existing.get(str(rel))):
                    continue
                # A missing snapshot link can point to an existing damaged blob on the first attempt.
                download_modes = (True,) if dest.is_file() else (False, True)
                for force in download_modes:
                    hf_hub_download(
                        repo,
                        name,
                        revision=MODEL_REVISIONS[repo],
                        cache_dir=root / "hf/hub",
                        token=False,
                        force_download=force,
                    )
                    if file_sha256(dest) == digest:
                        break
                else:
                    raise ValueError(f"{repo}/{name} differs from the pinned SHA-256")
                if commit is not None and name.endswith((".safetensors", ".bin")):
                    commit()
        verify_shards(root)
        for rel, spec in REFERENCES.items():
            dest = root / rel
            if _is_verified(dest, spec["sha256"], existing.get(rel)):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as tmp:
                source_file(Path(tmp), spec).replace(dest)
        data = root / "data-v3"
        stale = [
            name
            for name, digest in DATA_SHA256.items()
            if not _is_verified(data / name, digest, existing.get(f"data-v3/{name}"))
        ]
        if stale:
            with TemporaryDirectory(dir=root) as tmp:
                rebuilt = Path(tmp) / "prepared"
                prepare(root / "sources", rebuilt)
                data.mkdir(exist_ok=True)
                for name in stale:
                    if file_sha256(rebuilt / name) != DATA_SHA256[name]:
                        raise ValueError(f"{name} differs from the frozen pilot data")
                    (rebuilt / name).replace(data / name)
        probe_models(root)
        ready = {
            "protocol": PROTOCOL,
            "models": MODEL_REVISIONS,
            "sources": REFERENCES,
            "files": {name: file_stamp(root / name, digest) for name, digest in expected_files().items()},
        }
        with atomic_writer(ready_path) as out:
            json.dump(ready, out, sort_keys=True, indent=2)
            out.write("\n")
        return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--full-hash", action="store_true", help="reread all cached files during offline verification")
    args = parser.parse_args()
    if args.full_hash and args.action != "verify":
        parser.error("--full-hash applies to verify")
    ready = (
        prepare_assets(args.root) if args.action == "prepare" else verify_assets(args.root, full_hash=args.full_hash)
    )
    sys.stdout.write(json.dumps(ready, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
