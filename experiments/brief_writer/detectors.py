"""Passage-level scores from the released MAGE, ConPara and Falcon Binoculars detectors."""

import hashlib
import json
import math
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import constants, hf_hub_download, snapshot_download
from tokenizers import AddedToken
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)
from transformers.convert_slow_tokenizer import DebertaV2Converter

DETECTOR_REVISIONS = {
    "mage": {
        "yaful/MAGE": "0d82ca0fdf6ebef5babb813cc11bd8eb2552c846",
        "yafuly/MAGE": "6d11f851184b9f04166f952ddc1f47727f36710f",
    },
    "conpara": {
        "SES-Lab-OTH/deberta-conpara": "a5f896f20f14259cf8a966fa4ae2012bd8d80164",
        "microsoft/deberta-v3-large": "64a8c8eab3e352a784c658aef62be1662607476f",
        "SES-Lab-OTH/deberta-conpara (source)": "b6388ca8b95b75c057f5e6dfa3ee5b7c3f92eced",
    },
    "binoculars": {
        "tiiuae/falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
        "tiiuae/falcon-7b-instruct": "8782b5c5d8c9290412416618f36a133653e85285",
        "ahans30/Binoculars": "c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8",
    },
}
# Authors' demo detect(), rawguard.pt threshold_margin, and default Falcon low-fpr mode, respectively.
OPERATING_POINTS = {
    "mage": (3.08583984375, ">"),
    "conpara": (2.9423828125, ">"),
    "binoculars": (-0.8536432310785527, ">"),
}
MAGE_CLEANER_PACKAGES = {"clean-text": "0.6.0", "Unidecode": "1.4.0", "ftfy": "6.3.1", "emoji": "1.7.0"}
MAGE_CLEANER_PATH = "deployment/utils.py"
MAGE_CLEANER_SHA256 = "64791a5c776ad56e2896ffd51c351c806db3cb35bd66194b3b933eba19625cec"
MAGE_WEIGHT_SHA256 = "faa61e5c1947367058280e5317b32fbf7b6335e7f4c12c34b4f34c83ad56b359"


def _reference(cache, repo, revision, filename, digest):
    """Load an author's normalization function from its verified source bytes."""
    path = cache / "brief-writer-detectors" / digest / Path(filename).name
    if not path.is_file():
        if constants.HF_HUB_OFFLINE:
            raise FileNotFoundError(f"Missing offline reference file {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{filename}"
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest, progress=False)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"{path} differs from the pinned detector reference")
    namespace = {"__name__": f"brief_writer_{repo.split('/')[-1]}"}
    exec(compile(source, str(path), "exec"), namespace)
    return namespace


def _verify_weights(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path} differs from the released checkpoint")


def file_stamp(path, sha256):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256}


def _verify_mage_weights(cache, weight):
    root = cache.resolve().parent.parent
    ready = root / "ready.json"
    if cache.parts[-2:] == ("hf", "hub") and ready.is_file():
        snapshot_file = weight.parent.resolve() / weight.name
        if snapshot_file.is_relative_to(root):
            cached = json.loads(ready.read_bytes())["files"].get(str(snapshot_file.relative_to(root)))
            if cached == file_stamp(weight, MAGE_WEIGHT_SHA256):
                return
    _verify_weights(weight, MAGE_WEIGHT_SHA256)


def require_mage_cleaner():
    """Raise if the development scorer's text normalization dependencies differ from the reference."""
    for package, expected in MAGE_CLEANER_PACKAGES.items():
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            pins = " ".join(f"{p}=={v}" for p, v in MAGE_CLEANER_PACKAGES.items())
            raise RuntimeError(
                f"MAGE requires the reference cleaner in the scoring environment: {pins} ({package}: {actual})"
            )


def _mage(cache, device):
    require_mage_cleaner()
    revisions = DETECTOR_REVISIONS["mage"]
    cleaner = _reference(
        cache,
        "yafuly/MAGE",
        revisions["yafuly/MAGE"],
        MAGE_CLEANER_PATH,
        MAGE_CLEANER_SHA256,
    )["preprocess"]
    files = snapshot_download(
        "yaful/MAGE",
        revision=revisions["yaful/MAGE"],
        cache_dir=cache,
        token=False,
        local_files_only=constants.HF_HUB_OFFLINE,
        allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
    )
    _verify_mage_weights(cache, Path(files) / "pytorch_model.bin")
    tokenizer = AutoTokenizer.from_pretrained(files, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            files,
            local_files_only=True,
            use_safetensors=False,
            weights_only=True,
            dtype=torch.float32,
        )
        .to(device)
        .eval()
    )
    return tokenizer, cleaner, lambda inputs: model(**inputs).logits[0, 0]


def _conpara_tokenizer(backbone):
    # The authors used the Transformers 4 fast converter. The v5 native class normalizes differently.
    options = SimpleNamespace(vocab_file=str(Path(backbone) / "spm.model"), do_lower_case=False, split_by_punct=False)
    converter = DebertaV2Converter(options)
    options.convert_tokens_to_ids = {piece.piece: i for i, piece in enumerate(converter.proto.pieces)}.__getitem__
    return PreTrainedTokenizerFast(
        tokenizer_object=converter.converted(),
        bos_token="[CLS]",
        eos_token="[SEP]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token=AddedToken("[UNK]", normalized=True, special=True),
        pad_token="[PAD]",
        mask_token="[MASK]",
    )


def _conpara(cache, device):
    revisions = DETECTOR_REVISIONS["conpara"]
    normalize = _reference(
        cache,
        "SES-Lab-OTH/deberta-conpara",
        revisions["SES-Lab-OTH/deberta-conpara (source)"],
        "src/unicode_preprocessing_v2.py",
        "b93a6c43cb061d833d1f0cfca3d0e2f5000672e4a214740a34be75c4386384be",
    )["unicode_normalize"]
    backbone = snapshot_download(
        "microsoft/deberta-v3-large",
        revision=revisions["microsoft/deberta-v3-large"],
        cache_dir=cache,
        local_files_only=constants.HF_HUB_OFFLINE,
        allow_patterns=["config.json", "spm.model", "tokenizer_config.json"],
        token=False,
    )
    tokenizer = _conpara_tokenizer(backbone)
    weights = hf_hub_download(
        "SES-Lab-OTH/deberta-conpara",
        "rawguard.pt",
        revision=revisions["SES-Lab-OTH/deberta-conpara"],
        cache_dir=cache,
        local_files_only=constants.HF_HUB_OFFLINE,
        token=False,
    )
    _verify_weights(weights, "a0a4eaf8914471b76102703e9de25ab5e7d49a49e3d5b529036ef4f61e72ab7c")
    # Three NumPy metadata arrays accompany the published state dict.
    allowed = [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        np.dtypes.Int64DType,
        np.dtypes.Float32DType,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    if state["threshold_margin"] != OPERATING_POINTS["conpara"][0]:
        raise ValueError("ConPara checkpoint threshold differs from the registered operating point")
    config = AutoConfig.from_pretrained(backbone, local_files_only=True)
    model = torch.nn.Module()
    model.encoder = AutoModel.from_config(config)
    hidden = config.hidden_size
    model.classifier = torch.nn.Sequential(
        torch.nn.Linear(hidden, hidden // 2),
        torch.nn.GELU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(hidden // 2, 2),
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device).eval()

    def margin(inputs):
        logits = model.classifier(model.encoder(**inputs).last_hidden_state[:, 0]).float()
        return logits[0, 1] - logits[0, 0]

    return tokenizer, lambda passage: re.sub(r"\s+", " ", normalize(passage)).strip(), margin


def _binoculars_score(observer, performer, inputs, pad_id):
    # Hans et al., binoculars/metrics.py. The denominator uses every non-pad position, including the last one.
    ids = inputs["input_ids"]
    mask = inputs["attention_mask"][:, 1:]
    losses = F.cross_entropy(performer[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    loss = (losses * mask).sum(1) / mask.sum(1)
    cross = F.cross_entropy(performer.flatten(0, 1), observer.softmax(-1).flatten(0, 1), reduction="none")
    keep = ids != pad_id
    entropy = (cross.view_as(ids) * keep).sum(1) / keep.sum(1)
    return -(loss.float() / entropy.float())[0]


def _binoculars(cache, device):
    models, tokenizers = [], []
    for repo in ("tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct"):
        kwargs = {
            "revision": DETECTOR_REVISIONS["binoculars"][repo],
            "cache_dir": cache,
            "token": False,
            "trust_remote_code": False,
        }
        tokenizers.append(AutoTokenizer.from_pretrained(repo, **kwargs))
        models.append(
            AutoModelForCausalLM.from_pretrained(repo, **kwargs, dtype=torch.bfloat16, device_map={"": device}).eval()
        )
    tokenizer = tokenizers[0]
    if tokenizer.get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Falcon detector checkpoints have different vocabularies")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def ratio(inputs):
        observer, performer = (model(**inputs, use_cache=False).logits for model in models)
        return _binoculars_score(observer, performer, inputs, tokenizer.pad_token_id)

    return tokenizer, str, ratio


def _score_passage(text, name, device, tokenizer, normalize, forward):
    if not isinstance(text, str):
        raise TypeError("The detector expects the visible answer as text")
    cleaned = normalize(text)
    result = {"status": "empty", "tokens": 0, "score": None, "prefix_score": None}
    if not cleaned.strip():
        return result
    options = {"return_tensors": "pt", "return_token_type_ids": False, "padding": False}
    inputs = tokenizer(cleaned, truncation=False, **options)
    count = result["tokens"] = inputs["input_ids"].shape[-1]
    if not count or (name == "binoculars" and count < 2) or (name == "conpara" and len(text.split()) < 25):
        result["status"] = "too_short"
        return result
    cap = 4096 if name == "mage" else 512
    clipped = count > cap
    if clipped:
        inputs = tokenizer(cleaned, truncation=True, max_length=cap, **options)
    with torch.inference_mode():
        value = float(forward(inputs.to(device)))
    if math.isfinite(value):
        result["status"] = "overflow" if clipped else "ok"
        result["prefix_score" if clipped else "score"] = value
    else:
        result["status"] = "nonfinite"
    return result


def load_detector(name, device, *, cache_dir=None):
    """Load one pinned detector and return a callable with larger scores indicating machine-written text."""
    loaders = {"mage": _mage, "conpara": _conpara, "binoculars": _binoculars}
    if name not in loaders:
        raise ValueError(f"Unknown detector {name!r}, expected one of {tuple(loaders)}")
    torch.set_float32_matmul_precision("highest")
    components = loaders[name](Path(cache_dir or constants.HF_HUB_CACHE), device)
    return lambda text: _score_passage(text, name, device, *components)
