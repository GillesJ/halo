import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import LoraConfig
from records import json_digest, read_jsonl
from safetensors.torch import load_file
from shade_online import (
    PROTOCOL,
    WHOLE_GROUPS,
    BoundaryTarget,
    CappedRule,
    GPTTraceReward,
    ShadeGRPOTrainer,
    adjusted_margins,
    boundary_rewards,
    boundary_target,
    build_trainer,
    capped_rewards,
    classify,
    draw_journal,
    generate_inprocess,
    group_rewards,
    group_shuffled,
    grpo_config,
    halo_adapter_dir,
    latest_checkpoint,
    log_sigmoid,
    restore_halo_adapter,
    rewind_ledgers,
    saved_checkpoint,
)
from shade_online_eval import repetition, type_token_ratio
from trl.trainer.utils import use_adapter

from halo.checkpoint.adapters import is_expert_lora_key
from halo.distributed.expert_parallel.moe_layer.expert_lora import EXPERT_LORA_RANK_MULTIPLE, expert_lora_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

HERE = Path(__file__).parent
PLAN_18, PLAN_19 = (
    json.loads((HERE / name).read_text()) for name in ("shade-online-protocol.json", "deep-detector-protocol.json")
)
BUDGET = 1024
TEMPLATE = "<|message_user|><|content_text|>{{messages[0].content}}<|end_message|><|message_model|>"
MARGINS = {"alpha": 10.0, "bravo": 12.0, "charlie": 8.0, "delta": 15.0, "echo": 11.0, "foxtrot": 9.0}
# Mini's text attention, as plan 18 adapts it; plan 19's expert targets are peeled by Halo's loader, built here directly.
LORA = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=PLAN_18["lora"]["target_modules"])
EXPERT_LORA = ExpertLoraSpec(r=EXPERT_LORA_RANK_MULTIPLE, alpha=2 * EXPERT_LORA_RANK_MULTIPLE)
SLOPE = PLAN_19["reward"]["length_slope"]
# Plan 18's arms and rule exist only under its protocol.
plan_18 = pytest.mark.skipif(PROTOCOL["iteration"] != 18, reason="plan 18's arms A and B")


def _ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _answer(tokenizer, word, words=160, *, close=True):
    """A Mini completion: a reasoning block, then one visible block of ``words`` copies of ``word``."""
    body = "<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>" + " ".join([word] * words)
    return _ids(tokenizer, body + ("<|end_message|><|content_model_end_sampling|>" if close else ""))


def _completions(tokenizer):
    """Brief 0: five valid draws, one short, one cut by the budget, one unparsable. Brief 1: one valid draw, seven
    short."""
    cut = _answer(tokenizer, "golf", 400, close=False)[:BUDGET]
    unparsable = _ids(tokenizer, "<|content_text|>" + " ".join(["hotel"] * 160) + "<|content_model_end_sampling|>")
    first = [_answer(tokenizer, w) for w in ("alpha", "bravo", "charlie", "delta", "echo")]
    first += [_answer(tokenizer, "india", 12), cut, unparsable]
    second = [_answer(tokenizer, "foxtrot")] + [_answer(tokenizer, "juliet", 20 + k) for k in range(7)]
    return first + second


def _scorer(texts):
    return [MARGINS[text.split()[0]] for text in texts]


def _state(step):
    return type("State", (), {"global_step": step})()


@plan_18
def test_valid_draws_earn_their_negated_margin_and_short_draws_the_group_floor():
    kinds = ["valid", "valid", "short", "cut", "valid"]
    margins = [10.0, 12.0, None, None, 8.0]
    assert group_rewards(kinds, margins, "B", group_id="g", step=0) == [-10.0, -12.0, -12.0, None, -8.0]


@plan_18
def test_a_group_without_a_valid_draw_carries_no_reward():
    assert group_rewards(["short", "cut", "short"], [None] * 3, "B", group_id="g", step=0) == [None] * 3


@plan_18
def test_the_control_permutes_valid_rewards_within_the_group_and_repeats_itself():
    kinds = ["valid"] * 6 + ["short", "cut"]
    margins = [10.0, 12.0, 8.0, 15.0, 11.0, 9.0, None, None]
    own = group_rewards(kinds, margins, "B", group_id="g", step=4)
    shuffled = group_rewards(kinds, margins, "A", group_id="g", step=4)
    assert shuffled == group_rewards(kinds, margins, "A", group_id="g", step=4)
    assert sorted(shuffled[:6]) == sorted(own[:6]) and shuffled[:6] != own[:6]
    assert shuffled[6:] == own[6:] == [-15.0, None]
    assert shuffled != group_rewards(kinds, margins, "A", group_id="g", step=8)


def test_classify_reads_minis_blocks(tokenizer):
    kinds = [classify(tokenizer, ids, BUDGET)["kind"] for ids in _completions(tokenizer)]
    assert kinds[:8] == ["valid"] * 5 + ["short", "cut", "cut"]
    assert kinds[8:] == ["valid"] + ["short"] * 7


@plan_18
def test_the_reward_refuses_a_batch_that_splits_a_group(tokenizer):
    reward = GPTTraceReward("B", tokenizer, _scorer, BUDGET, 8, lambda *_: None)
    ids = _completions(tokenizer)
    groups = ["g0"] * 7 + ["g1"] * 9
    with pytest.raises(ValueError, match="whole groups"):
        reward([None] * 16, [None] * 16, ids, groups, _state(0), id=groups)


def _tiny_mini(tokenizer):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"], tokenizer)
    model.config._attn_implementation = "eager"
    model.config.get_text_config()._attn_implementation = "eager"
    return model


def _rows():
    return [
        {"prompt": "alpha brief", "group_id": "g0", "id": "b0"},
        {"prompt": "bravo brief", "group_id": "g1", "id": "b1"},
    ]


class FixedDraws(ShadeGRPOTrainer):
    """The trainer with its sampler replaced by fixed completions, so every downstream step runs as in a real run."""

    completions = None

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations, has_tool_images=False):
        return [list(c) for c in self.completions], None


def _train(tmp_path, tokenizer, arm, trainer_cls, max_steps=4, **overrides):
    tokenizer.chat_template = TEMPLATE
    model = _tiny_mini(tokenizer)
    reward = GPTTraceReward(arm, tokenizer, _scorer, BUDGET, 8, draw_journal(tmp_path))
    args = grpo_config(
        tmp_path,
        max_steps,
        bf16=False,
        use_cpu=True,
        gradient_checkpointing=True,
        save_steps=4,
        # Two briefs per generation keep the tiny run at four optimizer steps per generation.
        **{"max_completion_length": BUDGET, "generation_batch_size": 16, **overrides},
    )
    trainer = build_trainer(model, tokenizer, LORA, reward, _rows(), args, tmp_path, lambda: None, trainer_cls)
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
    trainer.train()
    after = dict(trainer.model.named_parameters())
    return trainer, before, after


def _expected_advantages(rewards):
    values = torch.tensor([float("nan") if r is None else r for r in rewards])
    mean = torch.nanmean(values)
    kept = values[~values.isnan()]
    std = kept.std() if kept.numel() > 1 else torch.tensor(float("nan"))
    return torch.nan_to_num((values - mean) / (std + 1e-4), nan=0.0).tolist()


@plan_18
@pytest.mark.parametrize("arm", ["B", "A"])
def test_trl_receives_the_rewards_advantages_sampled_ids_and_loss_masks(tmp_path, tokenizer, arm):
    FixedDraws.completions = _completions(tokenizer)
    trainer, before, after = _train(tmp_path, tokenizer, arm, FixedDraws)
    draws = read_jsonl(tmp_path / "draws.jsonl")
    received = read_jsonl(tmp_path / "received.jsonl")
    assert [d["kind"] for d in draws] == ["valid"] * 5 + ["short", "cut", "cut", "valid"] + ["short"] * 7
    rewards = [d["reward"] for d in draws]
    assert sorted(r for r in rewards[:5]) == sorted(
        -MARGINS[w] for w in ("alpha", "bravo", "charlie", "delta", "echo")
    )
    if arm == "B":
        assert rewards[:5] == [-10.0, -12.0, -8.0, -15.0, -11.0]
    assert rewards[5] == min(rewards[:5]) and rewards[6:8] == [None, None]
    assert rewards[8:] == [-9.0] * 8
    expected = _expected_advantages(rewards[:8]) + _expected_advantages(rewards[8:])
    assert len(received) == 16 and {r["step"] for r in received} == {0, 1, 2, 3}
    by_completion = {d["completion_sha256"]: (d, a) for d, a in zip(draws, expected, strict=True)}
    for row in received:
        if row["supervised_tokens"] == 0:
            continue
        draw, advantage = by_completion[row["completion_sha256"]]
        assert row["advantage"] == pytest.approx(advantage, abs=1e-5)
        assert row["supervised_tokens"] == draw["output_tokens"]
    # Only the draw the budget cut leaves the loss; the unparsable draw stays in it at advantage 0.
    assert sum(r["supervised_tokens"] == 0 for r in received) == 1
    assert sum(r["supervised_tokens"] > 0 and r["advantage"] == 0 for r in received) == 1 + 8
    assert sorted(json_digest(c) for c in FixedDraws.completions) == sorted(d["completion_sha256"] for d in draws)
    changed = [n for n, p in before.items() if not torch.equal(p, after[n].detach())]
    assert changed and all("lora_" in n for n in changed)


@plan_18
def test_a_real_generation_trains_and_checkpoints(tmp_path, tokenizer):
    trainer, before, after = _train(tmp_path, tokenizer, "B", ShadeGRPOTrainer, max_completion_length=6)
    draws = read_jsonl(tmp_path / "draws.jsonl")
    assert len(draws) == 16 and all(d["output_tokens"] <= 6 for d in draws)
    saved = read_jsonl(tmp_path / "saved.jsonl")
    assert [s["step"] for s in saved] == [4]
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoints/checkpoint-4"
    logs = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert any("shade/generation_seconds" in entry for entry in logs)


@plan_18
def test_the_sampler_refuses_prompts_that_need_padding(tmp_path, tokenizer):
    tokenizer.chat_template = TEMPLATE
    reward = GPTTraceReward("B", tokenizer, _scorer, BUDGET, 8, draw_journal(tmp_path))
    args = grpo_config(tmp_path, 4, bf16=False, use_cpu=True, max_completion_length=6, generation_batch_size=16)
    trainer = build_trainer(_tiny_mini(tokenizer), tokenizer, LORA, reward, _rows(), args, tmp_path, lambda: None)
    with pytest.raises(ValueError, match="one prompt length"):
        trainer._generate_single_turn([[1, 2, 3], [1, 2]], None, {}, 8)


def test_a_resume_rewinds_the_ledgers_to_its_checkpoint(tmp_path):
    for name in ("draws.jsonl", "texts.jsonl", "received.jsonl", "metrics.jsonl", "saved.jsonl"):
        (tmp_path / name).write_text("".join(json.dumps({"step": step}) + "\n" for step in (4, 7, 8, 9, 12)))
    rewind_ledgers(tmp_path, 8)
    steps = {name: [r["step"] for r in read_jsonl(tmp_path / name)] for name in ("draws.jsonl", "metrics.jsonl")}
    assert steps == {"draws.jsonl": [4, 7], "metrics.jsonl": [4, 7, 8]}
    assert [r["step"] for r in read_jsonl(tmp_path / "saved.jsonl")] == [4, 7, 8]
    assert [r["step"] for r in read_jsonl(tmp_path / "received.jsonl")] == [4, 7]


def test_the_boundary_reward_rises_as_a_draw_falls_below_the_target():
    kinds = ["valid", "valid", "valid", "short", "cut"]
    rewards = boundary_rewards(kinds, [8.0, 10.0, 12.0, None, None], 10.0, 2.0)
    assert rewards[1] == pytest.approx(0.5)
    assert rewards[0] == pytest.approx(1 / (1 + math.exp(-1))) and rewards[0] > rewards[1] > rewards[2]
    assert rewards[3] == rewards[2] and rewards[4] is None
    assert boundary_rewards(["short", "cut"], [None, None], 10.0, 2.0) == [None, None]


def test_the_target_is_a_quantile_of_the_window_before_the_batch():
    target = BoundaryTarget(0.25, 4, 2.0, SLOPE)
    assert target.tau([4.0, 1.0, 3.0, 2.0]) == 2.0, "no history: the batch's own quantile"
    target.extend([4.0, 1.0, 3.0, 2.0])
    target.extend([10.0, 11.0])
    assert target.history == [3.0, 2.0, 10.0, 11.0]
    assert target.tau([-50.0]) == 3.0, "with history the batch does not move its own target"


def test_the_target_history_is_rebuilt_from_the_draws_before_the_resume_point(tmp_path):
    rows = [(0, 1.0), (0, None), (8, 2.0), (16, 3.0), (24, 4.0)]
    for name in ("draws.jsonl", "saved.jsonl"):
        (tmp_path / name).write_text("".join(json.dumps({"step": s, "adjusted_margin": m}) + "\n" for s, m in rows))
    rewind_ledgers(tmp_path, 16)
    target = boundary_target(tmp_path, PLAN_19["reward"])
    assert target.history == [1.0, 2.0]
    assert (target.quantile, target.window, target.temperature, target.slope) == (0.25, 512, 2.0, SLOPE)
    assert boundary_target(tmp_path, PLAN_18["reward"]) is None


def test_the_length_adjustment_takes_a_pure_length_effect_out_of_a_group(tmp_path, tokenizer):
    """Margins that follow the parent's length fit exactly earn one reward whatever each draw's length."""
    lengths = [160, 200, 260, 320, 400, 500, 640, 800]
    completions = [_answer(tokenizer, "alpha", n) for n in lengths]

    def by_length(texts):
        return [26.75 - SLOPE * math.log(len(t.split())) for t in texts]

    assert adjusted_margins([5.0, None, 7.0], [100, 0, 400], SLOPE) == pytest.approx(
        [5.0 + SLOPE * math.log(100 / 250), None, 7.0 + SLOPE * math.log(400 / 250)]
    )
    target = BoundaryTarget(0.25, 512, 2.0, SLOPE)
    reward = GPTTraceReward("D", tokenizer, by_length, BUDGET, 8, draw_journal(tmp_path), target)
    rewards = reward([None] * 8, [None] * 8, completions, ["g0"] * 8, _state(0), id=["b0"] * 8)
    assert rewards == pytest.approx([rewards[0]] * 8)
    draws = read_jsonl(tmp_path / "draws.jsonl")
    assert len({round(d["adjusted_margin"], 9) for d in draws}) == 1 and len({d["gpttrace"] for d in draws}) == 8
    assert target.history == [d["adjusted_margin"] for d in draws] and all(d["tau"] is not None for d in draws)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (None, ["iteration-18", ["A", "B"], "B", True]),
        ("deep-detector-protocol.json", ["iteration-19", ["D", "S"], "D", False]),
        ("capped-reward-protocol.json", ["iteration-19a", ["G"], "G", True]),
    ],
)
def test_shade_protocol_selects_the_protocol_file(name, expected):
    env = {k: v for k, v in os.environ.items() if k != "SHADE_PROTOCOL"} | ({"SHADE_PROTOCOL": name} if name else {})
    probe = "import json, shade_online_protocol as p; print(json.dumps([p.ITERATION, p.ARMS, p.MAIN_ARM, p.VLLM_VALIDATION]))"
    found = subprocess.run(
        [sys.executable, "-c", probe], cwd=HERE, env=env, capture_output=True, text=True, check=True
    )
    assert json.loads(found.stdout) == expected


def _expert_mini(tokenizer):
    """Tiny Mini with native expert adapters on one-rank EP, as Halo's loader builds them from plan 19's targets."""
    tokenizer.chat_template = TEMPLATE
    return apply_ep_layers(_tiny_mini(tokenizer), single_process_ep_config(expert_lora=EXPERT_LORA))


def _expert_trainer(out, tokenizer, max_steps, **overrides):
    target = BoundaryTarget(0.25, 512, 2.0, SLOPE)
    reward = GPTTraceReward("D", tokenizer, _scorer, BUDGET, 8, draw_journal(out), target)
    args = grpo_config(
        out,
        max_steps,
        bf16=False,
        use_cpu=True,
        gradient_checkpointing=True,
        save_steps=4,
        **{"max_completion_length": BUDGET, "generation_batch_size": 16, **overrides},
    )
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1, expert_lora=EXPERT_LORA)
    model = _expert_mini(tokenizer)
    return build_trainer(
        model, tokenizer, LORA, reward, _rows(), args, out, lambda: None, FixedDraws, parallelism_config=parallelism
    )


def _expert_adapters(model):
    return {n: p for n, p in model.named_parameters() if n.endswith(("_lora_A", "_lora_B"))}


def test_expert_adapters_train_save_verify_and_resume(tmp_path, tokenizer):
    FixedDraws.completions = _completions(tokenizer)
    trainer = _expert_trainer(tmp_path, tokenizer, 4)
    experts = _expert_adapters(trainer.model)
    assert experts and all(p.requires_grad for p in experts.values()), "PEFT's wrap left the expert adapters frozen"
    trainer.train()
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in experts.values())
    assert all(p.abs().max() > 0 for n, p in experts.items() if n.endswith("_lora_B")), "an expert adapter never moved"

    checkpoint = tmp_path / "checkpoints/checkpoint-4"
    assert latest_checkpoint(tmp_path) == checkpoint
    entry = read_jsonl(tmp_path / "saved.jsonl")[-1]
    saved = load_file(halo_adapter_dir(checkpoint) / "adapter_model.safetensors")
    assert sum(map(is_expert_lora_key, saved)) == len(experts) and len(saved) > len(experts)
    assert json.loads((halo_adapter_dir(checkpoint) / "adapter_config.json").read_text())["ep_expert_lora"]["r"] == 8
    trained = {n: p.detach().clone() for n, p in experts.items()}

    rewind_ledgers(tmp_path, 4)
    resumed = _expert_trainer(tmp_path, tokenizer, 8)
    assert not any(torch.equal(p, trained[n]) for n, p in _expert_adapters(resumed.model).items() if "_lora_B" in n)
    restore_halo_adapter(resumed.model, checkpoint)
    assert all(torch.equal(p, trained[n]) for n, p in _expert_adapters(resumed.model).items())
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 8
    assert [e["step"] for e in read_jsonl(tmp_path / "saved.jsonl")] == [4, 8]
    assert saved_checkpoint(tmp_path, 4) == (checkpoint, entry)

    halo = halo_adapter_dir(tmp_path / "checkpoints/checkpoint-8") / "adapter_model.safetensors"
    halo.write_bytes(halo.read_bytes() + b" ")
    assert latest_checkpoint(tmp_path) == checkpoint, "a changed expert file must not resume"
    with pytest.raises(ValueError, match="no completely saved checkpoint"):
        saved_checkpoint(tmp_path, 8)


def test_the_kl_reference_reads_the_base_without_either_adapter(tmp_path, tokenizer):
    """TRL's reference pass disables the PeftModel's adapters; the expert adapters must go off with them."""
    FixedDraws.completions = _completions(tokenizer)
    trainer = _expert_trainer(tmp_path, tokenizer, 4, beta=0.05)
    model = trainer.accelerator.unwrap_model(trainer.model)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.5)
    ids = torch.tensor([_ids(tokenizer, "alpha brief and some words")])
    model.eval()
    with torch.no_grad():
        adapted = model(input_ids=ids).logits
        with use_adapter(model, None):
            assert not any(layer._expert_adapters_enabled for _, layer in expert_lora_layers(model))
            reference = model(input_ids=ids).logits
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.zero_()
        base = model(input_ids=ids).logits
    assert not torch.allclose(adapted, base), "premise: the adapters change the logits"
    torch.testing.assert_close(reference, base)


def test_inprocess_generation_batches_equal_prompt_lengths_and_repeats_itself(tokenizer):
    tokenizer.chat_template = TEMPLATE
    model = _tiny_mini(tokenizer).eval()
    rows = [
        {"id": f"{brief}#{d}", "group_id": brief, "prompt": prompt}
        for brief, prompt in (("b0", "alpha brief"), ("b1", "bravo brief and more words"))
        for d in range(3)
    ]
    decoding = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 6}
    batches = []
    first = generate_inprocess(model, tokenizer, rows, 17, decoding, on_batch=batches.append)
    assert [[r["id"] for r in batch] for batch in batches] == [["b0#0", "b0#1", "b0#2"], ["b1#0", "b1#1", "b1#2"]]
    assert all(len(r["output_token_ids"]) <= 6 and r["kind"] == "probe" for r in first)
    assert len({r["batch_seed"] for r in first}) == 2
    again = generate_inprocess(model, tokenizer, rows, 17, decoding)
    assert [r["output_token_ids"] for r in again] == [r["output_token_ids"] for r in first]
    rest = generate_inprocess(model, tokenizer, rows, 17, decoding, done={r["id"] for r in first[:3]})
    assert [r["id"] for r in rest] == ["b1#0", "b1#1", "b1#2"]


TAU, TEMPERATURE = 8.0, 1.0
# Twelve words in random order: few repeated trigrams, low lexical variety.
SMALL_VOCABULARY = "red blue green gold grey pink jade teal rust navy plum sand".split()
CALIBRATION = {
    kind: {"word_band": [100, 400], "repetition_3_limit": 0.2, "ttr_200_floor": 0.3, "slope": slope}
    for kind, slope in (("story", 0.84), ("raid", -2.44), ("copy", 1.1))
}


def test_the_capped_utility_falls_with_the_margin_and_flattens_below_the_target():
    def slope(m):
        return (log_sigmoid((TAU - m - 0.01) / TEMPERATURE) - log_sigmoid((TAU - m) / TEMPERATURE)) / 0.01

    margins = [-10.0, 0.0, 5.0, 8.0, 11.0, 20.0]
    utilities = [log_sigmoid((TAU - m) / TEMPERATURE) for m in margins]
    assert utilities == sorted(utilities, reverse=True)
    assert abs(slope(TAU - 3.5)) < 0.05 * abs(slope(TAU + 3)), (
        "a point below tau - 3 moves the reward a twentieth as much"
    )
    assert utilities[-1] == pytest.approx(TAU - 20.0, abs=1e-5), "far above the target it is linear in the margin"


def test_guarded_and_short_draws_take_the_groups_lowest_valid_utility():
    kinds = ["valid", "valid", "valid", "short", "cut"]
    adjusted = [5.0, 9.0, -20.0, None, None]
    rewards = capped_rewards(kinds, adjusted, [None, None, "repetition", None, None], TAU, TEMPERATURE)
    floor = min(log_sigmoid((TAU - a) / TEMPERATURE) for a in adjusted[:3])
    assert rewards[0] == pytest.approx(log_sigmoid(3.0)) and rewards[1] == pytest.approx(log_sigmoid(-1.0))
    assert rewards[2] == rewards[3] == floor and rewards[4] is None
    assert capped_rewards(["short", "cut"], [None, None], [None, None], TAU, TEMPERATURE) == [None, None]


@pytest.mark.parametrize(
    ("text", "words", "guard"),
    [
        (" ".join(f"w{i}" for i in range(500)), 500, "words"),
        ("one two three " * 60, 180, "repetition"),
        (" ".join(random.Random(0).choices(SMALL_VOCABULARY, k=200)), 200, "lexical_variety"),
        (" ".join(f"w{i}" for i in range(200)), 200, None),
    ],
)
def test_each_guard_refuses_its_draw(text, words, guard):
    rule = CappedRule(TAU, TEMPERATURE, CALIBRATION)
    if guard == "lexical_variety":
        assert repetition(text, 3) <= 0.2 and type_token_ratio(text) < 0.3, "premise: only the variety guard trips"
    assert rule.guard(text, words, "copy") == guard


def test_the_kind_slope_takes_a_pure_length_effect_out_of_a_group(tmp_path, tokenizer):
    lengths = [160, 180, 200, 220, 250, 280, 320, 380]
    completions = [_answer(tokenizer, "alpha", n) for n in lengths]
    variety = {n: " ".join(f"w{i}" for i in range(n)) for n in lengths}
    rule = CappedRule(TAU, TEMPERATURE, CALIBRATION)

    def by_length(texts):
        return [20.0 - CALIBRATION["copy"]["slope"] * math.log(len(t.split())) for t in texts]

    reward = GPTTraceReward("G", tokenizer, by_length, BUDGET, 8, draw_journal(tmp_path), rule)
    rewards = reward([None] * 8, [None] * 8, completions, ["g0"] * 8, _state(0), id=["b0"] * 8, kind=["copy"] * 8)
    draws = read_jsonl(tmp_path / "draws.jsonl")
    assert len({round(d["adjusted_margin"], 9) for d in draws}) == 1 and len({d["gpttrace"] for d in draws}) == 8
    assert {d["brief_kind"] for d in draws} == {"copy"}
    # The repeated word trips the guards, so every draw sits at the one floor; a varied text passes them.
    assert {d["guard"] for d in draws} == {"repetition"} and rewards == pytest.approx([rewards[0]] * 8)
    assert all(rule.guard(variety[n], n, "copy") is None for n in lengths)


def test_whole_groups_move_together_through_the_shuffle():
    torch.manual_seed(3)
    batch = {"ids": torch.arange(24), "names": [f"r{i}" for i in range(24)], "scalar": torch.tensor(1.0), "none": None}
    found = group_shuffled(batch, 8)
    groups = found["ids"].view(3, 8)
    assert sorted(found["ids"].tolist()) == list(range(24)) and found["ids"].tolist() != list(range(24))
    assert all(g.tolist() == list(range(int(g[0]), int(g[0]) + 8)) and int(g[0]) % 8 == 0 for g in groups)
    assert found["names"] == [f"r{i}" for i in found["ids"].tolist()]
    assert found["scalar"] is batch["scalar"] and found["none"] is None


@pytest.mark.skipif(not WHOLE_GROUPS, reason="plan 19a's one brief per optimizer step")
def test_every_optimizer_step_receives_the_eight_draws_of_one_brief(tmp_path, tokenizer):
    FixedDraws.completions = _completions(tokenizer)
    tokenizer.chat_template = TEMPLATE
    model = _tiny_mini(tokenizer)
    reward = GPTTraceReward(
        "G", tokenizer, _scorer, BUDGET, 8, draw_journal(tmp_path), CappedRule(TAU, 1.0, CALIBRATION)
    )
    args = grpo_config(
        tmp_path, 4, bf16=False, use_cpu=True, save_steps=4, max_completion_length=BUDGET, generation_batch_size=16
    )
    rows = [{**r, "kind": "copy"} for r in _rows()]
    trainer = build_trainer(model, tokenizer, LORA, reward, rows, args, tmp_path, lambda: None, FixedDraws)
    trainer.train()
    received = read_jsonl(tmp_path / "received.jsonl")
    # The two briefs' prompts differ, so a receipt's prompt digest names its brief, the budget-cut draw's included.
    by_step = {}
    for row in received:
        by_step.setdefault(row["step"], []).append(row["prompt_sha256"])
    assert sorted(by_step) == [0, 1, 2, 3] and all(len(v) == 8 and len(set(v)) == 1 for v in by_step.values())
    assert [len(set(by_step[s] + by_step[s + 1])) for s in (0, 2)] == [2, 2], "each generation covers both briefs"
