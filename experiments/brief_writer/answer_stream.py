"""What a page shows of an answer while it streams: the visible text so far and the answer's state, never its
reasoning."""

from generate import completion_spans


def stream_view(tokenizer, ids, budget, finished):
    """The visible text decoded so far, the reasoning token count and a state: ``thinking`` or ``writing`` while
    streaming, then ``done``, ``cut`` (budget reached) or ``parse_error``. Reasoning text is never returned."""
    spans, reasoning, stop = completion_spans(tokenizer, ids, budget)
    if spans is None:
        return "", reasoning, "parse_error"
    text = "".join(
        tokenizer.decode(ids[s:e], skip_special_tokens=False, clean_up_tokenization_spaces=False) for s, e in spans
    )
    if not finished:
        return text, reasoning, "writing" if spans else "thinking"
    return text, reasoning, "done" if stop == "eos" else "cut"
