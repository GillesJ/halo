"""Private iteration 15 full-document scorer on the existing cached assets."""

from pathlib import Path

import modal
from modal_train import opts, results

app = modal.App("halo-inkling-transfer-15", include_source=False)
ROOT = Path("/mnt/results/training-v1/iteration-15")


@app.function(**{**opts, "max_containers": 2}, timeout=2400)
def document_scores(detector: str, panel: str = "controls"):
    from transfer_scoring import score  # noqa: PLC0415

    if panel not in ("controls", "vanilla", "parent", "random", "ranked", "finalist"):
        raise ValueError("unknown transfer panel")
    results.reload()
    return score(ROOT, detector, panel, results.commit)
