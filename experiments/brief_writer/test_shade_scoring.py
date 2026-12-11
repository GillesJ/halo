import pytest
import torch
from journal import Journal
from shade_detector import margin_forward
from shade_reward import document_score
from shade_scoring import cached_readings, score_documents
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transfer_scoring import full_document
from transformers import ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast

WORDS = [f"w{i}" for i in range(40)]


@pytest.fixture(scope="module")
def components():
    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]"
    )
    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        global_attn_every_n_layers=3,
        local_attention=16,
        max_position_embeddings=1024,
        pad_token_id=0,
        cls_token_id=2,
        sep_token_id=3,
        classifier_pooling="mean",
        num_labels=2,
        attn_implementation="eager",
    )
    model = ModernBertForSequenceClassification(config).eval()
    return tokenizer, lambda text: text, margin_forward(model)


def _text(words, offset=0):
    return " ".join(WORDS[(offset + 7 * i) % len(WORDS)] for i in range(words))


# Empty, one window, exactly one window, the 1-token tail rule, three windows with a short tail.
TEXTS = ["   ", _text(30), _text(510, 1), _text(511, 2), _text(1417, 3), _text(200, 4)]


@pytest.mark.parametrize("rows_per_batch", [1, 3, 8])
def test_batched_readings_equal_the_scalar_full_document_reading(components, rows_per_batch):
    batched = score_documents(TEXTS, components, "cpu", rows_per_batch=rows_per_batch)
    for text, reading in zip(TEXTS, batched, strict=True):
        scalar = full_document(text, "gpttrace", "cpu", components)
        assert reading["status"] == scalar["status"]
        assert [(w["start"], w["end"]) for w in reading["windows"]] == [
            (w["start"], w["end"]) for w in scalar["windows"]
        ]
        for got, want in zip(reading["windows"], scalar["windows"], strict=True):
            assert got["score"] == pytest.approx(want["score"], abs=1e-5)
        if scalar["status"] == "ok":
            assert reading["score"] == pytest.approx(scalar["score"], abs=1e-5)
            assert reading["score"] == pytest.approx(document_score(reading["windows"]), abs=1e-12)


def test_the_tail_is_scored(components):
    (reading,) = score_documents([_text(1417, 3)], components, "cpu")
    assert [(w["start"], w["end"]) for w in reading["windows"]] == [(0, 510), (510, 1020), (1020, 1417)]


def test_nonfinite_window_makes_a_nonfinite_reading(components):
    tokenizer, normalize, forward = components

    def poisoned(tokens):
        values = forward(tokens)
        return torch.where(tokens["attention_mask"].sum(1) < 100, torch.nan, values)

    (reading,) = score_documents([_text(1100)], (tokenizer, normalize, poisoned), "cpu")
    assert reading["status"] == "nonfinite" and reading["score"] is None
    assert [(w["start"], w["end"]) for w in reading["windows"]] == [(0, 510), (510, 1020)]


def test_cache_scores_each_text_once_and_reuses_it(components, tmp_path):
    journal = Journal(tmp_path / "journal")
    texts = [TEXTS[1], TEXTS[4], TEXTS[1]]
    first, fresh = cached_readings(texts, components, "cpu", journal)
    assert fresh == 2 and first[0] == first[2]
    calls = []
    tokenizer, normalize, forward = components

    def counting(tokens):
        calls.append(tokens["input_ids"].shape)
        return forward(tokens)

    again, fresh = cached_readings(texts + [TEXTS[5]], (tokenizer, normalize, counting), "cpu", Journal(journal.root))
    assert fresh == 1 and again[:3] == first and len(calls) == 1
    assert again[3] == score_documents([TEXTS[5]], components, "cpu")[0]
