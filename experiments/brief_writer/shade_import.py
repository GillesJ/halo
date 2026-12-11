"""Verify the pinned BF16 grader conversion and its local runtime manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from records import file_sha256, write_json
from shade_grader import MODEL, PROTOCOL


def receipt(root):
    assets = root / "assets"
    source = assets / "mistral-nemo"
    weights = set(json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"].values())
    hashes = {}
    for name in sorted(
        weights | {"config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"}
    ):
        path = source / name
        rev, etag, *_ = (source / ".cache/huggingface/download" / (name + ".metadata")).read_text().splitlines()
        digest = file_sha256(path)
        # Small Hub files have Git blob IDs. LFS objects have SHA-256 IDs.
        identity = (
            digest
            if len(etag) == 64
            else hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\0" + path.read_bytes()).hexdigest()
        )
        if rev != PROTOCOL["grader"][1] or identity != etag:
            raise ValueError(f"unverified grader source {name}")
        hashes[name] = digest
    manifest = assets / "ollama/manifests/registry.ollama.ai/library" / MODEL / "latest"
    layers = json.loads(manifest.read_bytes())["layers"]
    if len(layers) != 1 or layers[0]["digest"] != "sha256:" + file_sha256(assets / "mistral-nemo-bf16.gguf"):
        raise ValueError("the serving layer differs from the converted weights")
    write_json(
        assets / "grader-import.json",
        {
            "source": PROTOCOL["grader"],
            "upstream_sha256": hashes,
            "converter": "https://github.com/ggml-org/llama.cpp/commit/47373271f971aa5a0a6462b286f4a7b5bd4ba644",
            "outtype": "bf16",
            "gguf_sha256": layers[0]["digest"].split(":")[1],
            "digest": file_sha256(manifest),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    receipt(cli.parse_args().root)
