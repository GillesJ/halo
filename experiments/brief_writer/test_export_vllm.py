import json

import export_vllm
import pytest
import torch
from records import file_sha256, write_json
from safetensors.torch import load_file, save_file

from tests.common.inkling2 import write_tiny_inkling2_release

LIVE = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear"
STORED = "model.llm.layers.0.attn.wq_du.weight"


@pytest.fixture(scope="module")
def tiny_release(tmp_path_factory):
    root = tmp_path_factory.mktemp("vllm_export")
    base = root / "base"
    write_tiny_inkling2_release(str(base), str(root / "reference"), loop=True)
    (base / "tiktoken").mkdir()
    (base / "tiktoken/tokenizer.model").write_bytes(b"tokenizer fixture")
    return base


@pytest.fixture
def adapter(tmp_path, tiny_release, monkeypatch):
    release = {
        str(path.relative_to(tiny_release)): file_sha256(path) for path in tiny_release.rglob("*") if path.is_file()
    }
    monkeypatch.setattr(export_vllm, "SHA256", release)
    directory = tmp_path / "adapter"
    directory.mkdir()
    write_json(
        directory / "adapter_config.json",
        {
            "base_model_name_or_path": str(tiny_release),
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj.linear"],
            "lora_alpha": 2,
            "r": 2,
        },
    )
    out_features, in_features = load_file(tiny_release / "model.safetensors")[STORED].shape
    save_file(
        {
            f"{LIVE}.lora_A.weight": torch.full((2, in_features), 0.25),
            f"{LIVE}.lora_B.weight": torch.full((out_features, 2), 0.5),
        },
        directory / "adapter_model.safetensors",
    )
    return directory


def test_export_folds_attention_without_changing_packed_experts(tiny_release, adapter, tmp_path):
    out = tmp_path / "packed"
    assert export_vllm.export_writer(tiny_release, adapter, out) == out
    receipt = export_vllm.verify_export(out, adapter)
    assert receipt["base_revision"] == export_vllm.REVISION
    assert receipt["files"]["tiktoken/tokenizer.model"] == file_sha256(tiny_release / "tiktoken/tokenizer.model")
    original_config = json.loads((adapter / "adapter_config.json").read_text())
    assert original_config["base_model_name_or_path"] == str(tiny_release)
    original = load_file(tiny_release / "model.safetensors")
    merged = load_file(out / "model.safetensors")
    assert merged.keys() == original.keys()
    assert torch.equal(merged[STORED], (original[STORED].float() + 0.25).to(original[STORED].dtype))
    for key in original.keys() - {STORED}:
        assert torch.equal(merged[key].reshape(-1).view(torch.uint8), original[key].reshape(-1).view(torch.uint8))
    with pytest.raises(FileExistsError):
        export_vllm.export_writer(tiny_release, adapter, out)
    write_json(adapter / "adapter_config.json", {**original_config, "lora_alpha": 1})
    with pytest.raises(ValueError, match="original adapter"):
        export_vllm.verify_export(out, adapter)
    write_json(adapter / "adapter_config.json", original_config)
    (out / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="recorded checksum"):
        export_vllm.verify_export(out, adapter)


def test_export_rejects_non_attention_tensors_without_publishing(tiny_release, adapter, tmp_path):
    weights = adapter / "adapter_model.safetensors"
    values = load_file(weights)
    save_file({**values, "lm_head.weight": torch.ones((1, 1))}, weights)
    out = tmp_path / "packed"
    with pytest.raises(ValueError, match="unsupported target"):
        export_vllm.export_writer(tiny_release, adapter, out)
    assert not out.exists()


def test_sequential_export_binds_both_lora_stages(tiny_release, adapter, tmp_path):
    import shutil  # noqa: PLC0415

    supervised = export_vllm.export_writer(tiny_release, adapter, tmp_path / "supervised")
    dpo = tmp_path / "dpo"
    shutil.copytree(adapter, dpo)
    with pytest.raises(ValueError, match="supervised parent"):
        export_vllm.export_writer(supervised, dpo, tmp_path / "final", parent_adapter=adapter)
    cfg = dpo / "adapter_config.json"
    write_json(cfg, dict(json.loads(cfg.read_text()), base_model_name_or_path=str(supervised)))
    final = export_vllm.export_writer(supervised, dpo, tmp_path / "final", parent_adapter=adapter)
    receipt = export_vllm.verify_export(final, dpo)
    assert receipt["parent"]["adapter"] == export_vllm.verify_export(supervised, adapter)["adapter"]
    expected = load_file(supervised / "model.safetensors")[STORED]
    assert torch.equal(load_file(final / "model.safetensors")[STORED], (expected.float() + 0.25).to(expected.dtype))
