import json
import subprocess
import sys
from pathlib import Path

import pytest
import shade_update
import torch
import yaml
from shade_trajectories import training_rows
from shade_update import adapter_delta, configuration

from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, build_tiny_family_checkpoint

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Halo's loader needs a CUDA device")
WORDS = ["question", "alpha", "bravo", "answer", "yes", "no", "maybe", "charlie"]


def test_resumed_steps_train_once_each_and_write_diagnostics(tmp_path, monkeypatch):
    """Two script launches: each trains exactly one new step on its own rows and changes the adapter."""
    tokenizer = make_offline_tokenizer()
    model = tmp_path / "model"
    build_tiny_family_checkpoint(TINY_DENSE_FAMILIES["qwen3"], str(model), tokenizer)
    tokenizer.save_pretrained(model)
    vocab = tokenizer.get_vocab()

    def draw(i, width):
        ids = [vocab[WORDS[(i + k) % len(WORDS)]] for k in range(3 + width)]
        return {"prefix_ids": ids[:3], "completion_ids": ids[3:], "behavior_logps": [-1.0] * width}

    # Widths 0, 1, 2, 0 per brief: a masked draw in every group, 12 supervised tokens per step.
    groups = [([draw(4 * g + d, d % 3) for d in range(4)], [0.1 + g, 0.5, -1.0, 0.2]) for g in range(4)]
    rows = training_rows(groups)
    diagnostics = {
        "validation": [
            {"id": "v", "prefix_ids": [vocab["question"]], "chosen_ids": [vocab["yes"]], "rejected_ids": [vocab["no"]]}
        ],
        "fixed": [{"id": "f", "prefix_ids": [vocab["question"]], "completion_ids": [vocab["alpha"], vocab["bravo"]]}],
    }
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "pad_token: '<pad>'\nmoe_balancing: none\nuse_peft: true\nlora_dropout: 0.0\n"
        "lora_target_modules: '.*self_attn\\.(q_proj|k_proj|v_proj|o_proj)'\n"
    )
    monkeypatch.setattr(shade_update, "RECIPE", recipe)
    previous = None
    for step in (1, 2):
        request = tmp_path / f"request-{step}.json"
        request.write_text(json.dumps({"rows": rows, "diagnostics": diagnostics}))
        config = configuration(tmp_path / "arm", request, step, previous)
        config.update(model_name_or_path=str(model), learning_rate=1e-2)
        (tmp_path / f"config-{step}.yaml").write_text(yaml.safe_dump(config))
        subprocess.run(
            [sys.executable, "shade_grpo.py", str(tmp_path / f"config-{step}.yaml")],
            check=True,
            cwd=Path(shade_update.__file__).parent,
        )
        out = tmp_path / "arm/checkpoints"
        checkpoint = out / f"checkpoint-{step}"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        received = json.loads((out / f"received-{step}.json").read_text())
        assert state["global_step"] == step
        assert sorted(r["row_index"] for r in received["rows"]) == list(range(16))
        assert sum(r["supervised_tokens"] for r in received["rows"]) == 12
        assert adapter_delta(checkpoint, previous)["l2"] > 0
        logged = [e for e in state["log_history"] if e.get("step") == step and "loss" in e]
        assert len(logged) == 1 and logged[0]["num_unmasked_output_tokens_seen"] == 12
        report = json.loads((out / f"diagnostics-{step}.json").read_text())
        assert {r["id"] for r in report["validation"]} == {"v"} and report["drift"][0]["tokens"] == 2
        previous = checkpoint
