"""Contract, reference-logit and opt-in offline checkpoint checks for the writing detectors."""

import math
from pathlib import Path

import detectors
import pytest
import torch
from detectors import (
    DETECTOR_REVISIONS,
    OPERATING_POINTS,
    _binoculars_score,
    _conpara_tokenizer,
    _reference,
    _score_passage,
    load_detector,
    require_mage_cleaner,
)
from huggingface_hub import constants
from transformers import BatchEncoding


def _tokenize(text, *, truncation, max_length=None, **_):
    ids = list(range(3, 3 + len(text.split())))
    if truncation:
        ids = ids[: max_length - 2]
    return BatchEncoding({"input_ids": torch.tensor([[1, *ids, 2]])})


@pytest.mark.parametrize(
    ("name", "text", "expected_status", "expected_tokens"),
    [
        ("mage", " \n ", "empty", 0),
        ("conpara", "word " * 24, "too_short", 26),
        ("conpara", "word " * 25, "ok", 27),
        ("conpara", "word " * 510, "ok", 512),
        ("conpara", "word " * 511, "overflow", 513),
        ("mage", "word " * 4094, "ok", 4096),
        ("mage", "word " * 4095, "overflow", 4097),
    ],
)
def test_full_answer_and_prefix_have_separate_denominators(name, text, expected_status, expected_tokens):
    def forward(batch):
        assert expected_status in {"ok", "overflow"}
        ids = batch["input_ids"][0]
        assert ids[0] == 1 and ids[-1] == 2
        assert len(ids) == min(expected_tokens, 4096 if name == "mage" else 512)
        return torch.tensor(0.75)

    result = _score_passage(text, name, "cpu", _tokenize, str.strip, forward)
    assert result == {
        "status": expected_status,
        "tokens": expected_tokens,
        "score": 0.75 if expected_status == "ok" else None,
        "prefix_score": 0.75 if expected_status == "overflow" else None,
    }


def test_one_falcon_token_and_nonfinite_results_are_unscored():
    def single_token(*_args, **_kwargs):
        return BatchEncoding({"input_ids": torch.tensor([[101]])})

    assert _score_passage("x", "binoculars", "cpu", single_token, str, None)["status"] == "too_short"
    result = _score_passage("text", "mage", "cpu", _tokenize, str, lambda _batch: math.nan)
    assert result == {"status": "nonfinite", "score": None, "prefix_score": None, "tokens": 3}


def test_native_decisions_use_the_release_cutoffs_and_orientation():
    assert OPERATING_POINTS == {
        "mage": (3.08583984375, ">"),
        "conpara": (2.9423828125, ">"),
        "binoculars": (-0.8536432310785527, ">"),
    }


@pytest.mark.parametrize(
    ("dtype", "reference"), [(torch.bfloat16, -0.7765362858772278), (torch.float32, -0.7802151441574097)]
)
def test_binoculars_matches_publisher_metric_on_fixed_logits(dtype, reference):
    # Goldens come from Binoculars metrics.py at c8ae2f9, using its non-sampling, mean mode.
    observer = torch.tensor([[[2.0, 0.5, 1.0], [1.0, 2.0, 0.3], [0.2, 0.9, 1.1], [0.0, 3.0, 1.0]]], dtype=dtype)
    performer = torch.tensor([[[0.1, 2.0, -0.3], [0.4, 1.4, 0.4], [1.0, 0.1, 2.1], [-0.3, 1.0, 2.0]]], dtype=dtype)
    inputs = {"input_ids": torch.tensor([[2, 1, 2, 0]]), "attention_mask": torch.ones(1, 4, dtype=torch.int64)}
    assert _binoculars_score(observer, performer, inputs, 0).item() == pytest.approx(reference, abs=1e-6)


def test_modified_normalizer_is_rejected_before_it_executes(tmp_path):
    digest = "0" * 64
    directory = tmp_path / "brief-writer-detectors" / digest
    directory.mkdir(parents=True)
    (directory / "utils.py").write_text("raise AssertionError()")
    with pytest.raises(ValueError, match="pinned detector reference"):
        _reference(tmp_path, "offline", "revision", "utils.py", digest)


def test_missing_cleaner_fails_before_download_or_generation(monkeypatch):
    def missing(package):
        raise detectors.PackageNotFoundError(package)

    monkeypatch.setattr(detectors, "version", missing)
    with pytest.raises(RuntimeError, match="clean-text==0.6.0"):
        require_mage_cleaner()


def test_cached_conpara_tokenizer_matches_released_fast_tokenizer_on_literal_specials():
    repo = "microsoft/deberta-v3-large"
    revision = DETECTOR_REVISIONS["conpara"][repo]
    backbone = Path(constants.HF_HUB_CACHE) / "models--microsoft--deberta-v3-large" / "snapshots" / revision
    if not (backbone / "spm.model").is_file():
        pytest.skip("requires the pinned public SentencePiece model")
    tokenizer = _conpara_tokenizer(backbone)
    text = "[CLS] prefix [SEP], literal [MASK] token [UNK]"
    assert tokenizer(text)["input_ids"] == [1, 1, 25916, 2, 366, 14846, 128000, 10704, 507, 3, 2]


@pytest.mark.parametrize(
    ("name", "repo", "weight", "score"),
    [
        ("mage", "yaful/MAGE", "pytorch_model.bin", 2.586761474609375),
        ("conpara", "SES-Lab-OTH/deberta-conpara", "rawguard.pt", -1.1947522163391113),
    ],
)
def test_cached_release_matches_reference(name, repo, weight, score):
    cache = Path(constants.HF_HUB_CACHE)
    release = cache / f"models--{repo.replace('/', '--')}" / "snapshots" / DETECTOR_REVISIONS[name][repo]
    if not constants.HF_HUB_OFFLINE or not (release / weight).is_file():
        pytest.skip("set HF_HUB_OFFLINE=1 and select a populated HF_HUB_CACHE to check released weights")
    passage = (
        "The report covers the spring season. The data came from five monthly field visits "
        "and show that the nests were empty on just two of those visits."
    )
    result = load_detector(name, "cpu")(passage)
    assert result["status"] == "ok" and result["tokens"] == 31
    assert result["score"] == pytest.approx(score, abs=5e-5)
    assert result["prefix_score"] is None
