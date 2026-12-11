"""Package an attention-only Inkling 2 Mini adapter into the packed release for inference."""

import argparse
import json
import logging
import os
import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from journal import host_lock
from records import file_sha256, json_digest, write_json
from safetensors import safe_open
from writer_release import BASE, REVISION, SHA256

RECEIPT = "inkling2-vllm-export.json"
INDEX = "model.safetensors.index.json"
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
_PROJECTIONS = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
_ADAPTER_KEY = re.compile(
    r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.([a-z_]+)\.linear\.lora_[AB]\.weight"
)


def _verify_files(root, files):
    for name, digest in files.items():
        path = root / name
        if not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"{path} differs from its recorded checksum")


def _adapter_hashes(adapter):
    if (adapter / "router_balancing_biases.pt").exists():
        raise ValueError("a router balancing sidecar cannot be packaged as an attention-only adapter")
    return {name: file_sha256(adapter / name) for name in _ADAPTER_FILES}


def _weight_files(root):
    files = {path.name for path in root.glob("model*.safetensors")}
    if not files:
        raise ValueError(f"{root} has no model safetensors")
    if (root / INDEX).is_file():
        files.add(INDEX)
    elif files != {"model.safetensors"}:
        raise ValueError(f"{root} has no index for its model shards")
    return files


def _open_weights(stack, root):
    weights = {}
    for name in sorted(_weight_files(root) - {INDEX}):
        reader = stack.enter_context(safe_open(root / name, framework="pt"))
        for key in reader.keys():  # noqa: SIM118 -- safe_open is not a mapping
            if key in weights:
                raise ValueError(f"{root} stores {key} in more than one shard")
            weights[key] = (name, reader)
    if (root / INDEX).is_file():
        expected = json.loads((root / INDEX).read_text(encoding="utf-8"))["weight_map"]
        if expected != {key: name for key, (name, _) in weights.items()}:
            raise ValueError(f"{root} model index differs from its stored weights")
    return weights


def _check_fold(base, merged, targets):
    with ExitStack() as stack:
        original, candidate = (_open_weights(stack, root) for root in (base, merged))
        if original.keys() != candidate.keys() or not targets <= original.keys():
            raise ValueError("the merge lost, added, or respelled checkpoint tensor keys")
        changed = False
        for key, (_, source) in original.items():
            output = candidate[key][1]
            a, b = source.get_slice(key), output.get_slice(key)
            if (a.get_dtype(), a.get_shape()) != (b.get_dtype(), b.get_shape()):
                raise ValueError(f"the merge changed the stored dtype or shape of {key}")
            # Compare the stored bits, including packed experts and FP8 tensors.
            a, b = (s.get_tensor(key).reshape(-1).view(torch.uint8) for s in (source, output))
            if not torch.equal(a, b):
                if key not in targets:
                    raise ValueError(f"the merge changed frozen tensor {key}")
                changed = True
        if not changed:
            raise ValueError("no attention weight changed after folding the adapter")


def verify_export(model_path, adapter, *, base=None):
    """Verify a packed export binds the exact pinned release and original PEFT adapter."""
    root = Path(model_path)
    receipt = json.loads((root / RECEIPT).read_text(encoding="utf-8"))
    metadata = {name: digest for name, digest in SHA256.items() if not name.startswith("model")}
    if (
        receipt.get("schema") != 1
        or receipt.get("base_model") != BASE
        or receipt.get("base_revision") != REVISION
        or receipt.get("adapter") != _adapter_hashes(Path(adapter))
        or set(receipt.get("files", {})) != metadata.keys() | _weight_files(root)
        or any(receipt["files"][name] != digest for name, digest in metadata.items())
    ):
        raise ValueError(f"{root} export receipt does not match the model and original adapter")
    if base is not None:
        _verify_files(Path(base), SHA256)
    _verify_files(root, receipt["files"])
    return receipt


def export_writer(base, adapter, out, *, parent_adapter=None):
    """Fold supported tensors on CPU and publish only a completely verified checkpoint."""
    from generate import adapter_metadata  # noqa: PLC0415 -- the generator also imports this verification module

    from halo.checkpoint.tools.adapter_merge import merge_peft_adapter  # noqa: PLC0415 -- export uses the Halo runtime

    base, adapter, out = (Path(path).absolute() for path in (base, adapter, out))
    base = base.resolve()
    if any(out.resolve().is_relative_to(source.resolve()) for source in (base, adapter)):
        raise ValueError("the export directory must be outside the base and original adapter")
    with host_lock(out):
        if os.path.lexists(out):
            raise FileExistsError(out)
        adapter_hashes = _adapter_hashes(adapter)
        parent = None
        if parent_adapter is None:
            _verify_files(base, SHA256)
        else:
            verified = verify_export(base, parent_adapter)
            parent = {"adapter": verified["adapter"], "weights": json_digest(verified["files"])}
        config_path = adapter / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        declared = config.get("base_model_name_or_path")
        if parent and (not declared or Path(declared).resolve() != base):
            raise ValueError("the preference adapter must declare its supervised parent")
        source = str(base) if declared and Path(declared).resolve() == base else BASE
        if adapter_metadata(adapter, source, REVISION) != adapter_hashes:
            raise ValueError("the original adapter changed while being checked")
        if config.get("peft_type") != "LORA":
            raise ValueError("an attention-only PEFT LoRA adapter is required")
        targets = set()
        with safe_open(adapter / "adapter_model.safetensors", framework="pt") as weights:
            for key in weights.keys():  # noqa: SIM118 -- safe_open is not a mapping
                match = _ADAPTER_KEY.fullmatch(key)
                if match is None or match[2] not in _PROJECTIONS:
                    raise ValueError(f"unsupported target in the attention-only adapter: {key}")
                targets.add(f"model.llm.layers.{match[1]}.attn.{_PROJECTIONS[match[2]]}.weight")
        if not targets:
            raise ValueError("the adapter contains no attention weights")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
            local_adapter, merged = (Path(temp) / name for name in ("adapter", "model"))
            local_adapter.mkdir()
            merged.mkdir(mode=0o700)
            shutil.copyfile(adapter / "adapter_model.safetensors", local_adapter / "adapter_model.safetensors")
            _verify_files(local_adapter, {"adapter_model.safetensors": adapter_hashes["adapter_model.safetensors"]})
            write_json(
                local_adapter / "adapter_config.json",
                {**config, "base_model_name_or_path": str(base), "revision": None},
            )
            merge_peft_adapter(str(local_adapter), str(merged), streaming=True, trust_remote_code=False)
            _check_fold(base, merged, targets)
            write_json(
                merged / "original_adapter_config" / "adapter_config.json",
                config if parent else {**config, "base_model_name_or_path": BASE, "revision": REVISION},
            )
            metadata = {name: digest for name, digest in SHA256.items() if not name.startswith("model")}
            _verify_files(merged, metadata)
            if _adapter_hashes(adapter) != adapter_hashes:
                raise ValueError("the original adapter changed during export")
            files = {**metadata, **{name: file_sha256(merged / name) for name in sorted(_weight_files(merged))}}
            write_json(
                merged / RECEIPT,
                {
                    "schema": 1,
                    "base_model": BASE,
                    "base_revision": REVISION,
                    "adapter": adapter_hashes,
                    "files": files,
                    **({"parent": parent} if parent else {}),
                },
            )
            merged.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="local pinned vanilla snapshot")
    parser.add_argument("--adapter", required=True, help="original attention-only PEFT adapter")
    parser.add_argument("--out", required=True, help="new packed checkpoint directory")
    parser.add_argument("--parent-adapter", help="supervised adapter used to produce a verified intermediate base")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info(
        "Verified packed checkpoint at %s",
        export_writer(args.base, args.adapter, args.out, parent_adapter=args.parent_adapter),
    )


if __name__ == "__main__":
    main()
