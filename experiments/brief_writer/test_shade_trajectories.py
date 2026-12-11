import copy

import pytest
import torch
from datasets import Dataset
from generate import parse_completion
from records import json_digest
from shade_grpo import SampledTokenGRPOTrainer
from shade_reward import INVALID_REWARD, human_reward
from shade_trajectories import group_rewards, split_draw, training_rows
from transformers import TrainerCallback

from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config, token_logps
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

LONG = "word " * 160
REASON = "<|message_model|><|content_thinking|>work<|end_message|>"
ANSWER = "<|message_model|><|content_text|>line one\n\nline two"
CLOSE = "<|end_message|><|content_model_end_sampling|>"


def _reading(score):
    return {"status": "ok", "windows": [{"start": 0, "end": 300, "score": score}], "score": score}


def test_split_draw_supervises_the_visible_answer_and_its_terminators(tokenizer):
    prompt = tokenizer.encode("<|message_user|><|content_text|>write<|end_message|>")
    output = tokenizer.encode(REASON + ANSWER + CLOSE)
    draw = split_draw(tokenizer, prompt, output, len(output) + 5)

    assert draw["prefix_ids"] + draw["completion_ids"] == prompt + output
    context = tokenizer.decode(draw["prefix_ids"][len(prompt) :], skip_special_tokens=False)
    assert context == REASON + "<|message_model|><|content_text|>"
    supervised = tokenizer.decode(draw["completion_ids"], skip_special_tokens=False)
    assert supervised == "line one\n\nline two" + CLOSE
    assert tokenizer.decode(draw["visible_token_ids"]) == draw["text"] == "line one\n\nline two"
    assert (draw["status"], draw["mask_reason"]) == ("ok", None)
    assert draw["reasoning_tokens"] == len(tokenizer.encode("work"))


def test_split_draw_masks_draws_without_one_visible_block(tokenizer):
    prompt = tokenizer.encode("<|message_user|>")
    cut_in_text = tokenizer.encode(REASON + ANSWER)
    draw = split_draw(tokenizer, prompt, cut_in_text, len(cut_in_text))
    assert tokenizer.decode(draw["completion_ids"]) == "line one\n\nline two"
    assert (draw["status"], draw["mask_reason"]) == ("token_limit", None)

    cases = {
        "no_visible_tokens": tokenizer.encode("<|message_model|><|content_thinking|>work"),
        "parse_error": tokenizer.encode("<|content_thinking|>work<|content_text|>leak<|end_message|>")
        + [tokenizer.eos_token_id],
        "interleaved_blocks": tokenizer.encode(ANSWER + "<|end_message|>" + ANSWER + CLOSE),
        "trailing_blocks": tokenizer.encode(
            REASON + ANSWER + "<|end_message|><|message_model|><|content_thinking|>more" + CLOSE
        ),
    }
    for reason, output in cases.items():
        draw = split_draw(tokenizer, prompt, output, len(output))
        assert draw["mask_reason"] == reason
        assert draw["completion_ids"] == [] and draw["prefix_ids"] == prompt + output


def test_split_draw_text_matches_the_generator_parser(tokenizer):
    for text in (REASON + ANSWER + CLOSE, REASON + ANSWER, "<|message_model|>editor<|content_text|>work" + CLOSE):
        output = tokenizer.encode(text)
        assert split_draw(tokenizer, [], output, 64)["text"] == parse_completion(tokenizer, output, 64)[0]


def test_arms_share_assignment_and_differ_only_in_detector_slot_order():
    draws = [{"status": "ok", "text": LONG}] * 3 + [{"status": "token_limit", "text": LONG}]
    readings = [_reading(1.0), _reading(-2.0), _reading(0.5), None]
    brief = {"short_request": False}
    assigned, shade, sources = group_rewards("B", draws, brief, readings, seed=17, group_id="g", update=3)
    assert sources is None
    assert shade == pytest.approx([human_reward(1.0), human_reward(-2.0), human_reward(0.5), INVALID_REWARD])
    _, control, sources = group_rewards("A", draws, brief, readings, seed=17, group_id="g", update=3)
    assert control[3] == INVALID_REWARD
    assert [shade[i] for i in sources] == control[:3]
    with pytest.raises(ValueError, match="unknown arm"):
        group_rewards("C", draws, brief, readings, seed=17, group_id="g", update=3)


def test_rows_carry_halo_advantages_and_refuse_misaligned_logps():
    draws = [{"prefix_ids": [3], "completion_ids": [4, 5], "behavior_logps": [-1.0, -2.0]}] * 4
    rewards = [0.9, 0.1, 0.1, INVALID_REWARD]
    rows = training_rows([(draws, rewards)])
    assert [r["advantage"] for r in rows] == compute_group_advantages(rewards, "z_norm", 0.0)
    assert [r["row_index"] for r in rows] == [0, 1, 2, 3]
    assert {r["group_size"] for r in rows} == {4}
    bad = [{**draws[0], "behavior_logps": [-1.0]}] + draws[1:]
    with pytest.raises(ValueError, match="align"):
        training_rows([(bad, rewards)])


class _GradientRecorder(TrainerCallback):
    def __init__(self, model):
        self.model = model
        self.gradients = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.gradients.append({n: p.grad.detach().clone() for n, p in self.model.named_parameters()})


def _sampled_groups(model, tokenizer):
    """Two briefs of four draws with uneven prompts and completions; one draw was cut off before its answer."""
    vocab = tokenizer.get_vocab()
    words = ["question", "alpha", "bravo", "answer", "yes", "no", "maybe", "charlie", "delta", "echo"]
    shapes = [
        [(3, 2), (3, 4), (3, 1), (3, 0)],
        [(5, 3), (2, 2), (4, 5), (1, 1)],
    ]
    groups = []
    for g, shape in enumerate(shapes):
        draws = []
        for d, (prompt_len, completion_len) in enumerate(shape):
            ids = [vocab[words[(g * 7 + d * 3 + i) % len(words)]] for i in range(prompt_len + completion_len)]
            prefix, completion = ids[:prompt_len], ids[prompt_len:]
            with torch.no_grad():
                logps = token_logps(model, torch.tensor([ids]))[0, prompt_len - 1 :].tolist()
            draws.append({"prefix_ids": prefix, "completion_ids": completion, "behavior_logps": logps})
        groups.append((draws, [[0.9, 0.2, 0.4, INVALID_REWARD], [0.1, 0.7, 0.3, 0.6]][g]))
    return groups


def test_halo_trainer_receives_sampled_ids_advantages_masks_and_the_registered_gradient(tmp_path):
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], tokenizer).float()
    model.config._attn_implementation = "eager"
    rows = training_rows(_sampled_groups(model.eval(), tokenizer))
    oracle = copy.deepcopy(model)
    args = offline_grpo_config(
        str(tmp_path),
        steps=1,
        save_steps=1,
        seed=17,
        kl_beta=0.0,
        learning_rate=0.0,
        evaluate=False,
        save=False,
        loss_type="dapo",
        advantage_method="z_norm",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        use_cpu=True,
        bf16=False,
        max_completion_length=8,
    )
    trainer = SampledTokenGRPOTrainer(
        model=model.train(),
        args=args,
        sampled_rows=Dataset.from_list(rows),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )
    recorder = _GradientRecorder(trainer.model)
    trainer.add_callback(recorder)
    trainer.train()

    received = {r["row_index"]: r for r in trainer.received}
    assert sorted(received) == list(range(len(rows))) and len(trainer.received) == len(rows)
    for row in rows:
        got = received[row["row_index"]]
        assert got["prompt_sha256"] == json_digest(row["prompt_input_ids"])
        assert got["supervised_tokens"] == len(row["completion_input_ids"])
        if row["completion_input_ids"]:
            assert got["completion_sha256"] == json_digest(row["completion_input_ids"])
            assert got["max_abs_logp_gap"] < 1e-5
        assert got["advantage"] == pytest.approx(row["advantage"], rel=1e-6)
        assert got["step"] == 1

    # Registered objective: -sum(A * log pi) over every supervised token of the step, divided by their count.
    numerator, tokens = 0.0, 0
    for row in rows:
        ids = torch.tensor([row["prompt_input_ids"] + row["completion_input_ids"]])
        width = len(row["completion_input_ids"])
        if width:
            numerator = numerator - row["advantage"] * token_logps(oracle, ids)[0, -width:].sum()
            tokens += width
    (numerator / tokens).backward()
    (gradients,) = recorder.gradients
    for name, parameter in oracle.named_parameters():
        torch.testing.assert_close(gradients[name], parameter.grad, rtol=1e-4, atol=1e-6, msg=name)
