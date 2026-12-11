"""Private iteration 15 development training and evaluation on the existing cached assets."""

from pathlib import Path

import modal
from modal_train import generate as original_generate
from modal_train import grade as original_grade
from modal_train import opts, results, serving

app = modal.App("halo-inkling-transfer-fit-15", include_source=False)
ROOT = Path("/mnt/results/training-v1/iteration-15")


@app.function(**{**opts, "max_containers": 2}, timeout=1800)
def fit(arm: str):
    from train_experiment import run  # noqa: PLC0415

    if arm not in ("random", "ranked"):
        raise ValueError("unknown pilot")
    import json  # noqa: PLC0415

    results.reload()
    for detector in ("binoculars", "conpara"):
        if not json.loads((ROOT / "controls" / detector / "thresholds.json").read_bytes())["levels"]["0.05"]:
            raise ValueError("calibration incomplete")
    if not (ROOT / "holdout/manifest.json").is_file():
        raise ValueError("fresh panel must be frozen before training")
    return run("dpo-transfer-" + arm, "screened-pilot", results.commit, resume_pilot=False)


@app.function(**{**opts, "gpu": None, "max_containers": 2}, timeout=1800)
def export(arm: str):
    from export_vllm import export_writer, verify_export  # noqa: PLC0415
    from modal_train import checkpoint, stage_path  # noqa: PLC0415

    results.reload()
    folder = stage_path("screened-pilot", "dpo-transfer-" + arm)
    parent = stage_path("full", "dpo-pedrotti")
    merged = folder / "merged"
    if not merged.exists():
        export_writer(parent / "merged", checkpoint(folder), merged, parent_adapter=checkpoint(parent))
    receipt = verify_export(merged, checkpoint(folder))
    results.commit()
    return receipt["adapter"]


@app.function(**{**opts, "image": serving, "max_containers": 2}, timeout=2400)
def generate(arm: str):
    return original_generate.local("screened-pilot", "dpo-transfer-" + arm, "development", "17")


@app.function(**{**opts, "max_containers": 2}, timeout=3600)
def grade(arm: str):
    return original_grade.local("screened-pilot", "dpo-transfer-" + arm, "development", "17")
