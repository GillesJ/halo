import functools
import math
import random
import re
import time

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from detector_credit import (
    CreditedReward,
    TokenCreditMixin,
    answer_token_credit,
    detector_attributions,
    normalized_origins,
    token_advantages,
)
from generate import parse_completion
from records import json_digest
from shade_detector import margin_forward
from shade_online import (
    GPTTraceReward,
    boundary_target,
    build_trainer,
    classify,
    draw_journal,
    grpo_config,
    training_rows,
)
from shade_online_protocol import MAIN_ARM
from shade_scoring import document_chunks, score_documents
from test_shade_online import BUDGET, LORA, TEMPLATE, FixedDraws, _completions, _rows, _scorer, _tiny_mini
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast
from trl import GRPOTrainer

SUBSTITUTIONS = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2026: "...", 0x200B: None, 0x2060: None}
WORDS = "the river flowed past an old bridge while a reader watched light move across water".split()


def stand_in(text):
    """A normalizer that rewrites typography, drops zero-width characters and collapses whitespace."""
    return re.sub(r"\s+", " ", text.translate(SUBSTITUTIONS))


def _noisy_text(words, seed):
    rng = random.Random(seed)
    out = []
    for k in range(words):
        word = rng.choice(WORDS)
        roll = rng.random()
        if roll < 0.08:
            word = f"“{word}”"
        elif roll < 0.14:
            word = word[:2] + "\u200b" + word[2:]
        elif roll < 0.18:
            word += "…"
        elif roll < 0.22:
            word += "’s"
        out.append(word + ("\n\n" if k % 37 == 36 else "  " if roll > 0.95 else " "))
    return "".join(out)


@pytest.fixture(scope="module")
def detector():
    """A tiny random two-class ModernBERT with a byte-level tokenizer wrapping each text in [CLS] ... [SEP]."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    specials = ["[PAD]", "[CLS]", "[SEP]"]
    backend.train_from_iterator(
        [_noisy_text(200, 0), stand_in(_noisy_text(200, 1))],
        trainer=trainers.BpeTrainer(
            special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), vocab_size=400
        ),
    )
    cls, sep = backend.token_to_id("[CLS]"), backend.token_to_id("[SEP]")
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", cls), ("[SEP]", sep)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]"
    )
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
        cls_token_id=cls,
        sep_token_id=sep,
        num_labels=2,
    )
    model = ModernBertForSequenceClassification._from_config(config, attn_implementation="eager").eval()
    return model, tokenizer


def test_origins_follow_a_normalizer_that_rewrites_drops_and_collapses():
    original = "A “quick”\u200b  fox…\n\njumps’ over"
    normalized = stand_in(original)
    assert normalized == 'A "quick" fox... jumps\' over'
    origins = normalized_origins(original, normalized)
    source = [original[a:b] for a, b in origins]
    # The closing quote's run also holds the dropped zero-width character and a collapsed space.
    assert source[normalized.index('"')] == "“" and source[normalized.rindex('"')].startswith("”")
    assert source[normalized.index("...") : normalized.index("...") + 3] == ["…"] * 3
    assert source[normalized.index("'")] == "’"
    assert origins[normalized.index("j")] == (original.index("j"), original.index("j") + 1)
    assert "\u200b" not in source


@pytest.mark.parametrize("seed", [3, 4])
def test_every_normalized_character_derives_from_its_origin_in_order(seed):
    original = _noisy_text(2500, seed)
    normalized = stand_in(original)
    started = time.monotonic()
    origins = normalized_origins(original, normalized)
    elapsed = time.monotonic() - started
    assert len(origins) == len(normalized) and elapsed < 5
    for char, (a, b) in zip(normalized, origins, strict=True):
        assert b > a and char in stand_in(original[a:b])
    assert all(x[0] <= y[0] for x, y in zip(origins, origins[1:], strict=False))


def _window_slope(model, ids, position):
    """d/ds of a window's margin with one position of the encoder input scaled by ``s``, at ``s = 1``, by forward-mode
    differentiation: no backward pass and no finite step, whose cancellation the float32 attention softmax swamps."""

    def tangent(module, args, output):
        direction = torch.zeros_like(output)
        direction[0, position] = output[0, position]
        return fwAD.make_dual(output, direction)

    hook = model.base_model.embeddings.register_forward_hook(tangent)
    try:
        with torch.no_grad(), fwAD.dual_level():
            ones = torch.ones(1, len(ids), dtype=torch.long)
            logits = model(input_ids=torch.tensor([ids]), attention_mask=ones).logits
            return float(fwAD.unpack_dual(logits[0, 1] - logits[0, 0]).tangent)
    finally:
        hook.remove()


def test_attribution_scores_match_score_documents_and_place_spans_on_the_original_text(detector):
    model, tokenizer = detector
    texts = [_noisy_text(40, 5), _noisy_text(700, 6), "   ", _noisy_text(5, 7)]
    readings = detector_attributions(model, tokenizer, stand_in, texts, "cpu")
    reference = score_documents(texts, (tokenizer, stand_in, margin_forward(model)), "cpu")
    assert [r["status"] for r in readings] == [r["status"] for r in reference] == ["ok", "ok", "too_short", "ok"]
    assert len(reference[1]["windows"]) >= 2
    for got, want in zip(readings, reference, strict=True):
        if want["status"] == "ok":
            assert got["score"] == pytest.approx(want["score"], abs=1e-5)
    for text, reading in zip(texts, readings, strict=True):
        cleaned = stand_in(text)
        native = tokenizer(cleaned, return_offsets_mapping=True, return_special_tokens_mask=True)
        content = [o for o, s in zip(native["offset_mapping"], native["special_tokens_mask"], strict=True) if not s]
        if reading["status"] != "ok":
            assert reading["spans"] == []
            continue
        for (a, b, _), (na, nb) in zip(reading["spans"], content, strict=True):
            assert cleaned[na:nb] in stand_in(text[a:b])
    # A text's shares do not depend on the texts it is read beside.
    for text, reading in zip(texts, readings, strict=True):
        (alone,) = detector_attributions(model, tokenizer, stand_in, [text], "cpu")
        assert [s[:2] for s in alone["spans"]] == [s[:2] for s in reading["spans"]]
        assert [s[2] for s in alone["spans"]] == pytest.approx([s[2] for s in reading["spans"]], rel=1e-4, abs=1e-9)


def test_shares_are_the_gradient_times_input_terms_of_the_document_margin(detector):
    model, tokenizer = detector
    model = model.double()
    try:
        text = _noisy_text(700, 8)
        (reading,) = detector_attributions(model, tokenizer, stand_in, [text], "cpu")
        chunks, count = document_chunks(tokenizer, stand_in, text)
        assert len(chunks) == 2
        for start, end, ids in chunks:
            weight = (end - start) / count
            for token in (start, start + 7, end - 1):
                slope = _window_slope(model, ids, 1 + token - start)
                assert reading["spans"][token][2] == pytest.approx(weight * slope, rel=1e-6)
        terms = [s for _, _, s in reading["spans"]]
        assert all(math.isfinite(t) for t in terms) and len({round(t, 12) for t in terms}) > len(terms) // 2
    finally:
        model.float()


def _ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _block_tokens(tokenizer, ids):
    """Indices of the tokens inside ``<|content_text|>`` blocks, found from the special tokens alone."""
    visible, end = tokenizer.convert_tokens_to_ids(["<|content_text|>", "<|end_message|>"])
    inside, found = False, set()
    for k, token in enumerate(ids):
        if token == visible:
            inside = True
        elif token in (end, tokenizer.eos_token_id):
            inside = False
        elif inside:
            found.add(k)
    return found


def test_credit_lands_on_the_visible_answer_tokens_only(tokenizer):
    answer = ["first block café ", "second 🙂 work line two"]
    ids = _ids(
        tokenizer,
        "<|content_thinking|>plan work<|end_message|><|message_model|><|content_text|>"
        + answer[0]
        + "<|end_message|><|message_model|><|content_thinking|>more line<|end_message|><|message_model|><|content_text|>"
        + answer[1]
        + "<|end_message|><|content_model_end_sampling|>",
    )
    text, status, _, _ = parse_completion(tokenizer, ids, BUDGET)
    assert status == "ok" and text == "".join(answer)
    inside = _block_tokens(tokenizer, ids)
    credit = answer_token_credit(tokenizer, ids, BUDGET, [(0, len(text), 3.0)])
    assert sum(credit) == pytest.approx(3.0)
    assert all(c == 0 for k, c in enumerate(credit) if k not in inside)
    assert all(credit[k] > 0 for k in inside if tokenizer.decode([ids[k]]).isascii())
    word = text.index("work")
    credit = answer_token_credit(tokenizer, ids, BUDGET, [(word, word + 4, 2.0)])
    hit = [k for k, c in enumerate(credit) if c]
    assert sum(credit) == pytest.approx(2.0) and set(hit) <= inside
    assert (
        "work" in tokenizer.decode(ids[hit[0] : hit[-1] + 1]) and len(tokenizer.decode(ids[hit[0] : hit[-1] + 1])) < 8
    )
    face = text.index("🙂")
    credit = answer_token_credit(tokenizer, ids, BUDGET, [(face, face + 1, 1.0)])
    (hit,) = [k for k, c in enumerate(credit) if c]
    # The emoji spans several byte tokens; the one completing it carries it.
    assert credit[hit] == pytest.approx(1.0) and tokenizer.decode(ids[: hit + 1]).endswith("🙂")
    assert tokenizer.decode(ids[:hit]).endswith("\ufffd")


def test_an_unparsable_completion_earns_no_credit(tokenizer):
    ids = _ids(tokenizer, "<|content_text|>loose text<|content_model_end_sampling|>")
    assert answer_token_credit(tokenizer, ids, BUDGET, []) == [0.0] * len(ids)


def test_token_advantages_keep_each_draws_mean_and_move_against_machine_credit():
    advantages = torch.tensor([1.5, -0.8, 0.7, 2.0, 0.9, 0.0])
    credit = torch.tensor(
        [
            [0.0, 0.1, 0.4, -0.2, 9.0, 0.3, 0.0, 0.0],  # an outlier the clip bounds
            [0.0, 0.2, -0.1, 0.3, 0.0, 0.1, 0.5, 0.0],
            [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0],  # a single credited token
            [0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0],  # no spread
            [0.1, 0.5, -0.3, 0.2, 0.0, 0.0, 0.0, 0.0],  # truncated: masked out
            [0.1, 0.5, -0.3, 0.2, 0.0, 0.0, 0.0, 0.0],  # advantage 0
        ]
    )
    mask = torch.ones_like(credit, dtype=torch.long)
    mask[:, 7] = 0
    mask[4] = 0
    out = token_advantages(advantages, credit, mask, alpha=0.5, clip=2.0)
    means = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    assert means[:4].tolist() == pytest.approx(advantages[:4].tolist(), abs=1e-6)
    assert torch.equal(out[2:], advantages[2:, None].expand(4, 8))
    row = credit[1, [1, 2, 3, 5, 6]]
    z = (row - row.mean()) / row.std(unbiased=False)
    assert out[1, [1, 2, 3, 5, 6]].tolist() == pytest.approx((-0.8 - 0.5 * 0.8 * z).tolist(), abs=1e-6)
    assert out[1, [0, 4, 7]].tolist() == pytest.approx([-0.8] * 3)
    assert out[0, 4] < out[0, 2] < out[0, 1] < out[0, 3] and out[1, 6] < out[1, 2]
    assert (out[0] - 1.5).abs().max() <= 0.5 * 1.5 * 2 * 2.0 + 1e-6
    assert out[0, 4] > 1.5 - 0.5 * 1.5 * 2.0 * 2  # clipped before re-centring


def _attribute(texts):
    """Stand-in detector readings with a credit that varies from character to character."""
    return [
        {"status": "ok", "score": 0.0, "spans": [(k, k + 1, ((7 * k) % 11 - 5) / 10) for k in range(len(t))]}
        for t in texts
    ]


class CreditedDraws(TokenCreditMixin, FixedDraws):
    """The fixed-draw trainer with token credit, recording each micro-batch's token advantages."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training:
            mask = inputs["completion_mask"].bool()
            for i in range(inputs["completion_ids"].size(0)):
                self.seen.append(
                    (
                        json_digest(inputs["completion_ids"][i][mask[i]].tolist()),
                        float(inputs["advantages"][i]),
                        inputs["token_advantages"][i][mask[i]].tolist(),
                    )
                )
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def _credited_trainer(tmp_path, tokenizer, reward_cls=CreditedReward, **overrides):
    """The fixed-draw trainer with credit on the reward of the protocol in force: its main arm and its rule."""
    tokenizer.chat_template = TEMPLATE
    FixedDraws.completions = _completions(tokenizer)
    gpttrace = GPTTraceReward(
        MAIN_ARM, tokenizer, _scorer, BUDGET, 8, draw_journal(tmp_path), boundary_target(tmp_path)
    )
    reward = reward_cls(gpttrace, tokenizer, BUDGET, _attribute)
    args = grpo_config(
        tmp_path,
        4,
        bf16=False,
        use_cpu=True,
        save_steps=4,
        **{"max_completion_length": BUDGET, "generation_batch_size": 16, **overrides},
    )
    cls = functools.partial(CreditedDraws, credit_alpha=0.5, credit_clip=2.0)
    trainer = build_trainer(_tiny_mini(tokenizer), tokenizer, LORA, reward, _rows(), args, tmp_path, lambda: None, cls)
    trainer.seen = []
    return trainer


def _expected_token_advantages(tokenizer, ids, advantage):
    """Only a valid draw's detector reading earns credit; any other draw keeps its plain advantage."""
    draw = classify(tokenizer, ids, BUDGET)
    spans = _attribute([draw["text"]])[0]["spans"] if draw["kind"] == "valid" else []
    credit = torch.tensor([answer_token_credit(tokenizer, ids, BUDGET, spans)])
    return token_advantages(torch.tensor([advantage]), credit, torch.ones_like(credit), 0.5, 2.0)[0].tolist()


def test_token_advantages_reach_the_loss_through_trls_shuffle_and_split(tmp_path, tokenizer):
    trainer = _credited_trainer(tmp_path, tokenizer)
    assert trainer.args.steps_per_generation == 16
    trainer.train()
    by_digest = {json_digest(c): c for c in FixedDraws.completions}
    seen = [s for s in trainer.seen if s[2]]
    assert len(trainer.seen) == 16 and len(seen) == 15
    varied = 0
    for digest, advantage, row in seen:
        ids = by_digest[digest]
        assert row == pytest.approx(_expected_token_advantages(tokenizer, ids, advantage), abs=1e-5)
        assert sum(row) / len(row) == pytest.approx(advantage, abs=1e-5)
        varied += advantage != 0 and max(row) - min(row) > 1e-3
    assert varied == 5  # the five valid draws of brief 0 with a nonzero advantage; brief 1's valid draw ties at 0


def test_the_loss_is_the_dapo_objective_on_token_advantages(tmp_path, tokenizer):
    trainer = _credited_trainer(tmp_path, tokenizer, beta=0.1)
    assert trainer.args.use_bias_correction_kl and trainer.loss_type == "dapo" and trainer.mask_truncated_completions
    model = trainer.model
    model.train()
    torch.manual_seed(1)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.data.normal_(0, 0.05)  # the policy leaves its reference, so the KL term carries a gradient
    trainer.current_gradient_accumulation_steps = trainer.args.gradient_accumulation_steps
    rows = training_rows(_rows())
    batch = trainer._generate_and_score_completions([dict(rows[0])] * 8 + [dict(rows[1])] * 8)
    assert batch["token_advantages"].shape == batch["completion_ids"].shape

    def gradients(loss_fn):
        model.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

    def by_hand():
        prompt, completion, mask = batch["prompt_ids"], batch["completion_ids"], batch["completion_mask"]
        size = completion.size(1)
        outputs = model(
            input_ids=torch.cat([prompt, completion], 1),
            attention_mask=torch.cat([batch["prompt_mask"], mask], 1),
            use_cache=False,
            output_router_logits=trainer.aux_loss_enabled,
        )
        logps = outputs.logits[:, -size - 1 : -1].float().log_softmax(-1).gather(-1, completion[..., None])[..., 0]
        ref, ratio = batch["ref_per_token_logps"], torch.exp(logps - logps.detach())
        # TRL's default bias correction weighs the KL term by the same ratio as the policy term.
        per_token = ratio * (-batch["token_advantages"] + 0.1 * (torch.exp(ref - logps) - (ref - logps) - 1))
        normalizer = batch["num_items_in_batch"] * trainer.args.gradient_accumulation_steps / 16
        loss = (per_token * mask).sum() / normalizer
        if trainer.aux_loss_enabled:
            loss = loss + trainer.router_aux_loss_coef * outputs.aux_loss / trainer.args.gradient_accumulation_steps
        return loss

    credited_loss, credited = gradients(lambda: trainer._compute_loss(model, batch))
    hand_loss, hand = gradients(by_hand)
    plain_loss, plain = gradients(lambda: GRPOTrainer._compute_loss(trainer, model, batch))
    assert float(credited_loss) == pytest.approx(float(hand_loss), rel=1e-5)
    assert float(credited_loss) == pytest.approx(float(plain_loss), rel=1e-5)  # equal at ratio 1: means are kept
    for name, grad in credited.items():
        assert torch.allclose(grad, hand[name], rtol=1e-4, atol=1e-7), name
    assert any(not torch.allclose(grad, plain[name], rtol=1e-3, atol=1e-6) for name, grad in credited.items())


class Forgetful(CreditedReward):
    """A reward that scores without crediting."""

    def __call__(self, prompts, completions, completion_ids, **kwargs):
        return self.reward(prompts, completions, completion_ids, **kwargs)


def test_the_mixin_refuses_a_batch_its_reward_did_not_credit(tmp_path, tokenizer):
    trainer = _credited_trainer(tmp_path, tokenizer, reward_cls=Forgetful)
    trainer.model.train()
    rows = training_rows(_rows())
    with pytest.raises(ValueError, match="token credit does not match"):
        trainer._generate_and_score_completions([dict(rows[0])] * 8 + [dict(rows[1])] * 8)
