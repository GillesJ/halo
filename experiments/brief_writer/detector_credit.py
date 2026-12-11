"""Per-token GPTTrace credit for TRL's GRPO: gradient-times-input attributions of the detector's document margin,
carried onto Mini's visible answer tokens and folded into token-level advantages that keep each draw's mean."""

import difflib
import itertools
import math
import re

import torch
from generate import completion_spans
from shade_detector import margin_forward
from shade_online import classify
from shade_scoring import document_chunks

_SEGMENT = re.compile(r"\s+|\S+")
_WORD = re.compile(r"\S+")


def _run_origins(original, start, end, normalized):
    """A rewritten run's origins: segment by segment where both sides alternate whitespace and text alike, else the
    whole run (an empty span for a pure insertion)."""
    ours = [m.span() for m in _SEGMENT.finditer(original, start, end)]
    theirs = [m.span() for m in _SEGMENT.finditer(normalized)]
    if [original[s].isspace() for s, _ in ours] != [normalized[s].isspace() for s, _ in theirs]:
        return [(start, end)] * len(normalized)
    return [span for span, (s, e) in zip(ours, theirs, strict=True) for _ in range(e - s)]


def _word_key(word):
    letters = "".join(c for c in word if c.isalnum()).casefold()
    return letters or word


def _char_origins(original, start, end, normalized):
    if original[start:end] == normalized:
        return [(i, i + 1) for i in range(start, end)]
    origins = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, original[start:end], normalized, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            origins += [(start + i, start + i + 1) for i in range(i1, i2)]
        else:
            origins += _run_origins(original, start + i1, start + i2, normalized[j1:j2])
    return origins


def normalized_origins(original, normalized):
    """For each character of ``normalized``, the span ``[start, end)`` of ``original`` it derives from: the character
    itself where both texts agree, the rewritten run where the normalizer replaced characters, and an empty span where
    it inserted one."""
    if original == normalized:
        return [(i, i + 1) for i in range(len(original))]
    # Words anchor the alignment by their letters and digits, which typography, zero-width and case rewrites leave
    # in place; whitespace runs, which normalizers rewrite freely, never anchor.
    words = [[m.span() for m in _WORD.finditer(text)] for text in (original, normalized)]
    keys = [
        [_word_key(text[s:e]) for s, e in spans] for text, spans in zip((original, normalized), words, strict=True)
    ]
    anchors = [
        (words[0][i1 + k], words[1][j1 + k])
        for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, *keys, autojunk=False).get_opcodes()
        if tag == "equal"
        for k in range(i2 - i1)
    ]
    origins, ours, theirs = [], 0, 0
    for (start, end), (nstart, nend) in [*anchors, ((len(original),) * 2, (len(normalized),) * 2)]:
        origins += _char_origins(original, ours, start, normalized[theirs:nstart])
        origins += _char_origins(original, start, end, normalized[nstart:nend])
        ours, theirs = end, nend
    return origins


def _content_offsets(tokenizer, cleaned, chunks):
    """The normalized-text offsets of the content tokens, checked against the ids ``document_chunks`` windowed."""
    native = tokenizer(cleaned, truncation=False, return_special_tokens_mask=True, return_offsets_mapping=True)
    content = [i for i, special in enumerate(native["special_tokens_mask"]) if not special]
    ids = [native["input_ids"][i] for i in content]
    first = content[0]
    for start, end, window in chunks:
        if window[first : first + end - start] != ids[start:end]:
            raise ValueError("the offset tokenization differs from the scored windows")
    return first, [native["offset_mapping"][i] for i in content]


def detector_attributions(model, tokenizer, normalize, texts, device, rows_per_batch=8):
    """GPTTrace's document margin of each text and its gradient-times-input terms at the encoder's input (the output
    of ``model.base_model.embeddings``), read on ``score_documents``'s windows.

    Returns one ``{"status", "score", "spans"}`` per text; ``spans`` lists ``(char_start, char_end, share)`` on the
    original text, one per content token, whose share is its term in its window margin weighted by the window's share
    of the content tokens, as ``score_documents`` weights the window. A token made only of characters the normalizer
    inserted has no original span and is left out. Raw token embeddings would not serve: the embedding LayerNorm
    makes the margin blind to each embedding's scale, so their gradient-times-input vanishes. A window batches only
    with windows of its own length: a padded row's fully masked attention can turn the backward pass NaN.
    """
    forward, encoder_inputs = margin_forward(model), []

    def capture(module, args, output):
        encoder_inputs.append(output.detach().requires_grad_())
        return encoder_inputs[-1]

    plans = [document_chunks(tokenizer, normalize, text) for text in texts]
    jobs = sorted(
        (
            (len(chunk[2]), doc, index)
            for doc, (chunks, _) in enumerate(plans)
            for index, chunk in enumerate(chunks or [])
        ),
        reverse=True,
    )
    batches = [
        run[i : i + rows_per_batch]
        for _, group in itertools.groupby(jobs, key=lambda job: job[0])
        for run in [list(group)]
        for i in range(0, len(run), rows_per_batch)
    ]
    cleaned = [normalize(text) for text in texts]
    offsets = [
        _content_offsets(tokenizer, clean, chunks) if chunks else None
        for clean, (chunks, _) in zip(cleaned, plans, strict=True)
    ]
    margins, terms = {}, {}
    hook = model.base_model.embeddings.register_forward_hook(capture)
    try:
        for batch in batches:
            encoder_inputs.clear()
            # The reward may run under inference mode, whose tensors autograd refuses.
            with torch.inference_mode(False), torch.enable_grad():
                ids = torch.tensor([plans[doc][0][index][2] for _, doc, index in batch], device=device)
                values = forward({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
                (hidden,) = encoder_inputs
                if hidden.shape[:2] != ids.shape:
                    raise ValueError("the encoder input is not one row per window; load the detector eager")
                (grad,) = torch.autograd.grad(values.sum(), hidden)
                rows = (grad * hidden).sum(-1).detach().float().cpu()
                values = values.detach()
            for row, (_, doc, index) in enumerate(batch):
                start, end, _ = plans[doc][0][index]
                first = offsets[doc][0]
                margins[doc, index] = float(values[row])
                terms[doc, index] = rows[row, first : first + end - start].tolist()
    finally:
        hook.remove()
    readings = []
    for doc, (text, (chunks, count)) in enumerate(zip(texts, plans, strict=True)):
        if chunks is None:
            readings.append({"status": "too_short", "score": None, "spans": []})
            continue
        values = [margins[doc, index] for index in range(len(chunks))]
        if not all(math.isfinite(v) for v in values + [t for i in range(len(chunks)) for t in terms[doc, i]]):
            readings.append({"status": "nonfinite", "score": None, "spans": []})
            continue
        origins = normalized_origins(text, cleaned[doc])
        token_offsets = offsets[doc][1]
        spans = []
        for index, (start, end, _) in enumerate(chunks):
            weight = (end - start) / count
            for (a, b), term in zip(token_offsets[start:end], terms[doc, index], strict=True):
                chars = origins[a:b]
                lo, hi = min((s for s, _ in chars), default=0), max((e for _, e in chars), default=0)
                if hi > lo:
                    spans.append((lo, hi, term * weight))
        score = sum((end - start) * v for (start, end, _), v in zip(chunks, values, strict=True)) / count
        readings.append({"status": "ok", "score": score, "spans": spans})
    return readings


def _token_pieces(tokenizer, ids):
    """The text each of ``ids`` adds to their joint decoding; a token ending inside a character adds nothing and the
    token completing it carries the character."""

    def decode(part):
        return tokenizer.decode(part, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    pieces, prefix, read = [], 0, 0
    for k in range(len(ids)):
        before, after = decode(ids[prefix:read]), decode(ids[prefix : k + 1])
        if len(after) > len(before) and not after.endswith("\ufffd"):
            pieces.append(after[len(before) :])
            prefix, read = read, k + 1
        else:
            pieces.append("")
    if read < len(ids):
        pieces[-1] = decode(ids[prefix:])[len(decode(ids[prefix:read])) :]
    if "".join(pieces) != decode(ids):
        raise ValueError("incremental decoding of a visible block differs from its joint decoding")
    return pieces


def answer_token_credit(tokenizer, ids, budget, spans):
    """Per completion token, the share of the visible-answer characters it decodes to; 0 on every other token.

    ``spans`` are ``(char_start, char_end, share)`` on ``generate.parse_completion``'s text of ``ids``, each share
    spread evenly over its characters.
    """
    segments, _, _ = completion_spans(tokenizer, ids, budget)
    credit = [0.0] * len(ids)
    if segments is None:
        return credit
    bounds, cursor = {}, 0
    for start, end in segments:
        for k, piece in zip(range(start, end), _token_pieces(tokenizer, ids[start:end]), strict=True):
            bounds[k] = (cursor, cursor + len(piece))
            cursor += len(piece)
    if any(b > cursor or a >= b for a, b, _ in spans):
        raise ValueError("an attribution span falls outside the visible answer")
    density = torch.zeros(cursor + 1, dtype=torch.float64)
    for a, b, share in spans:
        density[a] += share / (b - a)
        density[b] -= share / (b - a)
    mass = torch.cat([torch.zeros(1, dtype=torch.float64), density[:-1].cumsum(0).cumsum(0)]).tolist()
    for k, (a, b) in bounds.items():
        credit[k] = mass[b] - mass[a]
    return credit


def token_advantages(advantages, credit, mask, alpha, clip):
    """Token advantages ``A - alpha * |A| * z`` of a ``(B,)`` advantage and ``(B, T)`` credit under ``mask``.

    ``z`` is the credit standardized (population std) over the draw's masked tokens with nonzero credit, clipped to
    ``[-clip, clip]`` and re-centred there, so every draw's masked tokens keep mean advantage ``A``; it is 0 on other
    tokens, and on every token of a draw with fewer than 2 credited tokens or no spread in their credit.
    """
    credited = (credit != 0) & mask.bool()
    count = credited.sum(1, keepdim=True)
    mean = (credit * credited).sum(1, keepdim=True) / count.clamp(min=1)
    std = (((credit - mean) * credited).square().sum(1, keepdim=True) / count.clamp(min=1)).sqrt()
    usable = credited & (count >= 2) & (std > 0)
    z = torch.where(usable, ((credit - mean) / std).clamp(-clip, clip), 0)
    z = torch.where(usable, z - (z * usable).sum(1, keepdim=True) / count.clamp(min=1), 0)
    scalar = advantages.unsqueeze(1)
    return scalar - alpha * scalar.abs() * z


class CreditedReward:
    """A TRL reward function running ``reward``, then crediting each valid draw's visible answer tokens.

    ``attribute`` maps texts to ``detector_attributions`` readings. After each call ``token_credit`` holds one list per
    completion, in the order of ``completion_ids`` and as long as its completion; a draw that is not valid carries
    zeros.
    """

    def __init__(self, reward, tokenizer, budget, attribute):
        self.__name__ = reward.__name__
        self.reward, self.tokenizer, self.budget, self.attribute = reward, tokenizer, budget, attribute
        self.token_credit = None

    def __call__(self, prompts, completions, completion_ids, **kwargs):
        rewards = self.reward(prompts, completions, completion_ids, **kwargs)
        draws = [classify(self.tokenizer, ids, self.budget) for ids in completion_ids]
        valid = [i for i, d in enumerate(draws) if d["kind"] == "valid"]
        readings = dict(zip(valid, self.attribute([draws[i]["text"] for i in valid]) if valid else [], strict=True))
        self.token_credit = [
            answer_token_credit(self.tokenizer, ids, self.budget, readings[i]["spans"])
            if i in readings
            else [0.0] * len(ids)
            for i, ids in enumerate(completion_ids)
        ]
        return rewards


class TokenCreditMixin:
    """Mixed into a ``GRPOTrainer`` subclass, turns each draw's advantage into ``token_advantages`` of its credit.

    Exactly one reward function carries a ``token_credit`` attribute (``CreditedReward``'s contract); the trainer takes
    it once per generation batch, clears it, and carries the ``(B, T)`` result as ``token_advantages`` beside TRL's
    ``(B,)`` ``advantages`` through the shuffle and split, so the loss alone reads it.
    """

    def __init__(self, *args, credit_alpha, credit_clip, **kwargs):
        super().__init__(*args, **kwargs)
        sources = [f for f in self.reward_funcs if hasattr(f, "token_credit")]
        if len(sources) != 1:
            raise ValueError(f"token credit needs exactly one reward function with token_credit, found {len(sources)}")
        self.credit_source, self.credit_alpha, self.credit_clip = sources[0], credit_alpha, credit_clip

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        credit, self.credit_source.token_credit = self.credit_source.token_credit, None
        ids = output["completion_ids"]
        if credit is None or len(credit) != ids.size(0) or any(len(c) > ids.size(1) for c in credit):
            raise ValueError("the reward's token credit does not match this generation batch's completions")
        table = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)
        for row, values in enumerate(credit):
            table[row, : len(values)] = torch.tensor(values, dtype=torch.float32)
        output["token_advantages"] = token_advantages(
            output["advantages"], table, output["completion_mask"], self.credit_alpha, self.credit_clip
        )
        mode = "train" if self.model.training else "eval"
        credited = ((table != 0) & output["completion_mask"].bool()).sum(1) >= 2
        self._metrics[mode]["credit/credited_draws"].append(self.accelerator.gather(credited.float()).mean().item())
        return output

    def _compute_loss(self, model, inputs):
        return super()._compute_loss(model, {**inputs, "advantages": inputs["token_advantages"]})
