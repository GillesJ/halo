import json

import pytest
import torch
from generate import parse_completion
from safetensors.torch import save_file
from shade_forgetting import lost, severe
from shade_reward import INVALID_REWARD, SHORT_FORM_REWARD, human_reward
from shade_rollout import draw_seed, requests
from shade_update import adapter_delta, configuration, summarize, trajectories

REASON = "<|message_model|><|content_thinking|>work<|end_message|>"
CLOSE = "<|end_message|><|content_model_end_sampling|>"
LONG = " ".join(["line"] * 160)


def _draw(tokenizer, brief, d, text, *, cut=False):
    prompt = tokenizer.encode("<|message_user|>write<|end_message|>")
    body = REASON + "<|message_model|><|content_text|>" + text + ("" if cut else CLOSE)
    ids = tokenizer.encode(body)
    text, status, _, stop = parse_completion(tokenizer, ids, 2048)
    return {
        "kind": "draw",
        "id": brief["id"],
        "group_id": brief["group_id"],
        "update": 3,
        "draw": d,
        "seed": draw_seed(17, brief["group_id"], 3, d),
        "prompt_token_ids": prompt,
        "output_token_ids": ids,
        "behavior_logps": [-0.5] * len(ids),
        "text": text,
        "text_sha256": "x",
        "status": status,
        "stop_reason": stop,
        "reasoning_tokens": 1,
        "visible_words": len(text.split()),
    }


def _reading(score):
    return {"status": "ok", "score": score, "windows": [{"start": 0, "end": 160, "score": score}]}


@pytest.mark.parametrize("arm", ["A", "B"])
def test_trajectories_join_rewards_to_sampled_tokens(tokenizer, arm):
    story = {"id": "s", "group_id": "gs", "short_request": False}
    short = {"id": "t", "group_id": "gt", "short_request": True}
    draws = [_draw(tokenizer, story, d, LONG) for d in range(3)] + [_draw(tokenizer, story, 3, LONG, cut=True)]
    draws += [_draw(tokenizer, short, d, "tiny poem") for d in range(4)]
    batch = {"records": list(reversed(draws))}  # the join must not depend on record order
    readings = {i: _reading(s) for i, s in zip((7, 6, 5), (2.0, -1.0, 0.5), strict=True)}
    records, rows = trajectories(tokenizer, arm, 3, batch, [story, short], readings)

    assert [(r["group_id"], r["draw"]) for r in records] == [("gs", d) for d in range(4)] + [
        ("gt", d) for d in range(4)
    ]
    own = [human_reward(2.0), human_reward(-1.0), human_reward(0.5), INVALID_REWARD]
    assert [r["own_reward"] for r in records[:4]] == pytest.approx(own)
    if arm == "B":
        assert [r["reward"] for r in records[:4]] == pytest.approx(own)
    else:
        assert records[3]["reward"] == INVALID_REWARD
        assert sorted(r["reward"] for r in records[:3]) == pytest.approx(sorted(own[:3]))
    assert {r["reward"] for r in records[4:]} == {SHORT_FORM_REWARD}
    assert all(r["advantage"] == 0 for r in records[4:])
    for record, row in zip(records, rows, strict=True):
        draw = next(d for d in draws if (d["group_id"], d["draw"]) == (record["group_id"], record["draw"]))
        assert (
            row["prompt_input_ids"] + row["completion_input_ids"]
            == draw["prompt_token_ids"] + draw["output_token_ids"]
        )
        assert len(row["behavior_logps"]) == len(row["completion_input_ids"]) == record["supervised_tokens"]
        assert row["advantage"] == record["advantage"]
    summary = summarize(records)
    assert summary["tied_groups"] == 1 and summary["zero_advantage_rows"] == 4
    assert summary["kinds"] == {"detector": 3, "invalid": 1, "short_form": 4}


def test_trajectories_refuse_a_missing_draw(tokenizer):
    story = {"id": "s", "group_id": "gs", "short_request": True}
    batch = {"records": [_draw(tokenizer, story, d, "x") for d in range(3)]}
    with pytest.raises(ValueError, match="expected 4 draws"):
        trajectories(tokenizer, "B", 3, batch, [story], {})


def test_configuration_is_the_registered_step(tmp_path, monkeypatch):
    import shade_update  # noqa: PLC0415

    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "pad_token: '<|endoftext|>'\nmoe_balancing: none\nuse_peft: true\nlora_dropout: 0.0\n"
        "lora_target_modules: '.*attn.*'\nlearning_rate: 1.0e-04\n"
    )
    monkeypatch.setattr(shade_update, "RECIPE", recipe)
    config = configuration(tmp_path / "arm-B", tmp_path / "request.json", 5, tmp_path / "checkpoint-4")
    assert (config["max_steps"], config["resume_from_checkpoint"]) == (5, str(tmp_path / "checkpoint-4"))
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] == 16
    expected = {
        "learning_rate": 5e-6,
        "lr_scheduler_type": "constant",
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "kl_beta": 0.0,
        "loss_type": "dapo",
        "policy_gradient_formulation": "reinforce",
        "advantage_method": "z_norm",
        "min_log_prob": None,
        "save_only_model": False,
        "seed": 17,
    }
    assert {k: config[k] for k in expected} == expected
    assert "resume_from_checkpoint" not in configuration(tmp_path, tmp_path / "r.json", 1, None)


def test_adapter_delta_detects_changes(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    a = {"x.lora_A.weight": torch.ones(2, 2), "x.lora_B.weight": torch.zeros(2, 2)}
    save_file(a, first / "adapter_model.safetensors")
    assert adapter_delta(first, None)["l2"] == 0.0
    save_file({**a, "x.lora_B.weight": torch.full((2, 2), 0.5)}, second / "adapter_model.safetensors")
    assert adapter_delta(second, first) == {"l2": pytest.approx(1.0), "tensors_changed": 1, "tensors": 2}


def test_rollout_requests_use_registered_seeds():
    briefs = [{"id": "a", "group_id": "ga"}]
    probes = [{"id": "p", "group_id": "gp"}]
    planned = requests(briefs, probes, 7, 4)
    assert [r["seed"] for r in planned[:4]] == [draw_seed(17, "ga", 7, d) for d in range(4)]
    expected = int(__import__("hashlib").sha256(json.dumps([17, "ga", 7, 2]).encode()).hexdigest()[:16], 16) % 2**63
    assert planned[2]["seed"] == expected
    assert planned[4]["kind"] == "probe" and len(planned) == 5


def test_forgetting_rule_thresholds():
    assert severe(4, 12) and not severe(5, 16) and not severe(4, 11)
    assert lost({"narrative": 3, "instruction": 9}, {"narrative": 15, "instruction": 10}) == ["narrative"]


class FakeCalls:
    """Modal stages keyed like the controller's calls; probe counts come from ``counts`` by batch path."""

    def __init__(self, counts, fail=()):
        self.counts, self.fail, self.made = counts, list(fail), []

    def __call__(self, name, *args):
        self.made.append((name, *args))
        if (name, *args) in self.fail:
            self.fail.remove((name, *args))
            raise RuntimeError("lost container")
        if name == "rollout":
            return {"path": f"u{args[1]}"}
        if name == "probe":
            return {"path": f"confirm-{args[1]}"}
        if name == "probe_report":
            return self.counts.get(args[0], {"narrative": 16, "instruction": 11})
        if name == "train":
            return {"source": {"halo": "h", "experiment": "e"}}
        return {}


BASELINE = {"probes-1": {"narrative": 16, "instruction": 11}, "probes-2": {"narrative": 16, "instruction": 12}}
SOURCE = {"halo": "h", "experiment": "e"}


def test_confirmed_forgetting_stops_the_arm_and_survives_a_restart(tmp_path, monkeypatch):
    import shade_run  # noqa: PLC0415 -- the controller needs modal, which only the Halo image provides here

    monkeypatch.setattr(shade_run, "LOCAL", tmp_path)
    monkeypatch.setattr(shade_run, "billed", lambda: 0.0)
    lost_narrative = {"narrative": 3, "instruction": 11}
    calls = FakeCalls({"u5": lost_narrative, "u9": lost_narrative, "confirm-8": {"narrative": 2, "instruction": 12}})
    assert shade_run.Arm(calls, "B", BASELINE, SOURCE).run(13) == 8
    events = [json.loads(line) for line in (tmp_path / "arm-B/forgetting.jsonl").open()]
    assert [(e["step"], e.get("action")) for e in events] == [(4, "alert"), (8, "stop")]
    assert ("train", "B", 9) not in calls.made and ("probe", "B", 8, "probes-2") in calls.made
    restarted = FakeCalls({})
    assert shade_run.Arm(restarted, "B", BASELINE, SOURCE).run(13) == 8 and restarted.made == []


def test_a_crash_after_a_probe_keeps_the_alert_and_records_the_probe_once(tmp_path, monkeypatch):
    import shade_run  # noqa: PLC0415

    monkeypatch.setattr(shade_run, "LOCAL", tmp_path)
    monkeypatch.setattr(shade_run, "billed", lambda: 0.0)
    counts = {"u5": {"narrative": 3, "instruction": 11}}
    with pytest.raises(RuntimeError, match="lost container"):
        shade_run.Arm(FakeCalls(counts, fail=[("train", "A", 5, SOURCE)]), "A", BASELINE, SOURCE).run(9)
    resumed = FakeCalls(counts)
    arm = shade_run.Arm(resumed, "A", BASELINE, SOURCE)
    assert arm.alert == {"step": 4, "severe": ["narrative"]}
    assert arm.run(9) == 9
    events = [json.loads(line) for line in (tmp_path / "arm-A/forgetting.jsonl").open()]
    assert [(e["step"], e.get("action")) for e in events] == [(4, "alert"), (8, "cleared")]
    assert ("probe_report", "u5", "probes-1") not in resumed.made


def test_the_controller_refuses_receipts_from_other_code(tmp_path, monkeypatch):
    import shade_run  # noqa: PLC0415

    monkeypatch.setattr(shade_run, "LOCAL", tmp_path)
    monkeypatch.setattr(shade_run, "billed", lambda: 0.0)
    with pytest.raises(RuntimeError, match="other code"):
        shade_run.Arm(FakeCalls({}), "A", BASELINE, {"halo": "h", "experiment": "changed"}).run(2)


def test_the_controller_stops_at_the_cash_authorization(tmp_path, monkeypatch):
    import shade_run  # noqa: PLC0415

    monkeypatch.setattr(shade_run, "LOCAL", tmp_path)
    monkeypatch.setattr(shade_run, "billed", lambda: 50.0)
    calls = FakeCalls({})
    with pytest.raises(RuntimeError, match="authorization"):
        shade_run.Arm(calls, "B", BASELINE, SOURCE).run(3)
    assert calls.made == []


def test_a_capability_first_lost_at_a_confirmation_step_starts_its_own_alert(tmp_path, monkeypatch):
    import shade_run  # noqa: PLC0415

    monkeypatch.setattr(shade_run, "LOCAL", tmp_path)
    monkeypatch.setattr(shade_run, "billed", lambda: 0.0)
    counts = {"u5": {"narrative": 3, "instruction": 11}, "u9": {"narrative": 15, "instruction": 2}}
    calls = FakeCalls(counts)
    assert shade_run.Arm(calls, "A", BASELINE, SOURCE).run(9) == 9
    events = [json.loads(line) for line in (tmp_path / "arm-A/forgetting.jsonl").open()]
    assert [(e["step"], e.get("action")) for e in events] == [(4, "alert"), (8, "alert")]
    assert events[1]["severe"] == ["instruction"] and not any(c[0] == "probe" for c in calls.made)
    assert shade_run.Arm(FakeCalls({}), "A", BASELINE, SOURCE).alert == {"step": 8, "severe": ["instruction"]}
