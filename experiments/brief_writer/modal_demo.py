"""Modal stages of the Unsloppable Copywriter's demo and release: the side-by-side gallery on the template briefs, and
the upload of either released writer to a private Hub repository."""

import json
from pathlib import Path

import modal
from modal_train import checkpoint, opts, results, serving

app = modal.App("halo-inkling-demo", include_source=False)
# The upload needs the Hub write secret, which the gallery stages must not wait on.
upload = modal.App("halo-inkling-demo-upload", include_source=False)
PROTOCOL_ENV = modal.Secret.from_dict({"SHADE_PROTOCOL": "capped-reward-protocol.json"})
HF_WRITE = modal.Secret.from_name("hf-write", environment_name="main")
opts = {**opts, "secrets": [PROTOCOL_ENV]}
ROOT = Path("/mnt/results/iteration-19a")
WRITER = ROOT / "arm-G/snapshots/s0512"
ADAPTER = ROOT / "arm-G/checkpoints/checkpoint-512"
PARENT = Path("/mnt/results/training-v1/full/dpo-pedrotti")
DETECTOR = Path("/mnt/results/iteration-17/assets/gpttrace")
GALLERY = ROOT / "demo"
PICKS = ROOT / "demo-picks"
WRITERS = ("vanilla", "runA")
RELEASES = ("stage-1", "stage-2")
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]


def writer_model(writer):
    """The model folder and identity of a gallery writer: the pinned release, or run A's verified merged export."""
    from export_vllm import verify_export  # noqa: PLC0415
    from writer_release import BASE, REVISION  # noqa: PLC0415

    if writer == "vanilla":
        base = Path("/mnt/assets/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
        return base, {"model": BASE, "revision": REVISION}
    if writer == "runA":
        return WRITER, {**verify_export(WRITER, ADAPTER)["adapter"], "step": 512}
    raise ValueError(f"unknown writer {writer!r}")


def release_paths(release):
    """A released writer's merged export, the adapter folded last into it, and the earlier adapter it sits on; read
    from the results volume."""
    if release == "stage-1":
        return PARENT / "merged", checkpoint(PARENT), None
    if release == "stage-2":
        return WRITER, ADAPTER, checkpoint(PARENT)
    raise ValueError(f"unknown release {release!r}; choose from {RELEASES}")


def _generate(writer, probes, path):
    """``probes`` answered once each by ``writer`` at evaluation decoding into ``path``, seeded by their ids; a batch
    already there is reused."""
    from records import file_sha256  # noqa: PLC0415
    from shade_rollout import run, write_batch  # noqa: PLC0415

    results.reload()
    if path.is_file():
        return {"path": str(path), "sha256": file_sha256(path), "reused": True}
    model, identity = writer_model(writer)
    result = run(model, identity, [], probes, 0, 1, path.parent, results.commit)
    digest = write_batch(path, result)
    results.commit()
    return {"path": str(path), "sha256": digest, "reused": False, "generation_seconds": result["generation_seconds"]}


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 3600})
def gallery_generate(writer: str):
    """Each template example twice from ``writer``."""
    from demo_brief import gallery_probes, load_templates  # noqa: PLC0415

    return _generate(writer, gallery_probes(load_templates()), GALLERY / writer / "batch.json")


# Half an hour per writer bounds the search at about $4.10 of GPU time even if the spend watchdog lags.
@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 1800})
def picks_generate(writer: str):
    """Every pick-search brief six times from ``writer``."""
    from demo_brief import load_templates, pick_probes  # noqa: PLC0415

    return _generate(writer, pick_probes(load_templates()), PICKS / writer / "batch.json")


def _answer(record, margins, plain):
    return {
        "text": record["text"],
        "status": record["status"],
        "words": record["visible_words"],
        "margin": margins.get(record["id"]),
        "plain_margin": plain.get(record["id"]),
    }


def _summary(answers):
    from shade_online_eval import PASS_MARGIN  # noqa: PLC0415

    scored = [a["margin"] for a in answers if a["margin"] is not None]
    return {
        "answers": len(answers),
        "scored": len(scored),
        "mean_margin": sum(scored) / len(scored) if scored else None,
        "passes": sum(m <= PASS_MARGIN for m in scored),
        "passes_plain": sum(a["plain_margin"] is not None and a["plain_margin"] <= PASS_MARGIN for a in answers),
    }


def _score(probes, folder):
    """GPTTrace margins of both writers' answers to ``probes`` in ``folder``, raw and under the formatting control,
    as gallery examples with a per-writer summary: every answer kept, scored when complete with at least 150 words."""
    from demo_brief import load_templates  # noqa: PLC0415
    from generate import assignment_seed  # noqa: PLC0415
    from records import file_sha256, write_json  # noqa: PLC0415
    from shade_online import gpttrace_scorer  # noqa: PLC0415
    from shade_online_eval import PASS_MARGIN, plain_text, scorable  # noqa: PLC0415
    from shade_schedule import SEED  # noqa: PLC0415

    results.reload()
    templates = load_templates()
    batches = {w: json.loads((folder / w / "batch.json").read_bytes()) for w in WRITERS}
    score = gpttrace_scorer(DETECTOR, "cuda")
    answers = {}
    for writer, batch in batches.items():
        records = {r["id"]: r for r in batch["records"]}
        if set(records) != {p["id"] for p in probes}:
            raise ValueError(f"{writer}'s batch in {folder} does not answer the current briefs")
        keep = [r for r in records.values() if scorable(r)]
        margins = dict(zip((r["id"] for r in keep), score([r["text"] for r in keep]), strict=True))
        plain = dict(zip((r["id"] for r in keep), score([plain_text(r["text"]) for r in keep]), strict=True))
        answers[writer] = {i: _answer(r, margins, plain) for i, r in records.items()}
    gallery = {
        "pass_margin": PASS_MARGIN,
        "seed": SEED,
        "batches": {w: file_sha256(folder / w / "batch.json") for w in WRITERS},
        "settings": {w: batches[w]["settings"]["snapshot"] for w in WRITERS},
        "summary": {w: _summary(list(answers[w].values())) for w in WRITERS},
        "examples": [
            {
                "id": p["id"],
                "template": p["template"],
                "title": templates[p["template"]]["title"],
                "brief": p["prompt"],
                "seed": assignment_seed(SEED, p["id"]),
                **{w: answers[w][p["id"]] for w in WRITERS},
            }
            for p in probes
        ],
    }
    write_json(folder / "scored.json", gallery)
    results.commit()
    return gallery


@app.function(**{**opts, "max_containers": 1, "timeout": 1800})
def gallery_score():
    from demo_brief import gallery_probes, load_templates  # noqa: PLC0415

    return _score(gallery_probes(load_templates()), GALLERY)


@app.function(**{**opts, "max_containers": 1, "timeout": 1800})
def picks_score():
    from demo_brief import load_templates, pick_probes  # noqa: PLC0415

    return _score(pick_probes(load_templates()), PICKS)


@upload.function(
    **{
        **opts,
        "gpu": None,
        "cpu": 4,
        "memory": 16384,
        "timeout": 7200,
        "secrets": [HF_WRITE],
        "env": {"HF_HUB_OFFLINE": "0"},
    }
)
def upload_model(release: str, repo: str, card: str):
    """``release``'s verified merged writer under ``merged/``, the adapter folded last under ``adapter/`` and, for
    stage 2, the stage 1 adapter it sits on under ``adapter/parent/``, in the private Hub repository ``repo``, with
    ``card`` as its README."""
    from export_vllm import verify_export  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    results.reload()
    merged, adapter, parent = release_paths(release)
    receipt = verify_export(merged, adapter)
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=merged, path_in_repo="merged", ignore_patterns=["README.md"])
    folders = (("adapter", adapter), *((("adapter/parent", parent),) if parent else ()))
    for path_in_repo, folder in folders:
        api.upload_folder(repo_id=repo, folder_path=folder, path_in_repo=path_in_repo, allow_patterns=ADAPTER_FILES)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    hub = {f.rfilename: f.lfs.sha256 for f in api.model_info(repo, files_metadata=True).siblings if f.lfs}
    weights = {f"merged/{n}": d for n, d in receipt["files"].items() if n.endswith(".safetensors")}
    weights["adapter/adapter_model.safetensors"] = receipt["adapter"]["adapter_model.safetensors"]
    differ = sorted(name for name, digest in weights.items() if hub.get(name) != digest)
    if differ:
        raise ValueError(f"the Hub copy of {differ} differs from the export receipt")
    return {"repo": repo, "adapter": receipt["adapter"], "weights": weights}
