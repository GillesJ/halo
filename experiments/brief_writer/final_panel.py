"""Rebuild the sealed 300-premise WritingPrompts final panel from the public archive and its committed group IDs."""

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

from records import file_sha256, write_json, write_jsonl
from splits import FINAL_PANEL_SHA256
from transfer_holdout import ARCHIVE, panel_rows, test_groups

ARCHIVE_URL = "https://dl.fbaipublicfiles.com/fairseq/data/writingPrompts.tar.gz"
GROUPS = Path(__file__).with_name("final-panel.json")


def build(out, archive=None):
    """Write ``prompts.jsonl`` and ``manifest.json`` under ``out``; raises unless the panel matches the sealed digest."""
    record = json.loads(GROUPS.read_text())
    if record["archive_sha256"] != ARCHIVE or record["panel_sha256"] != FINAL_PANEL_SHA256:
        raise ValueError(f"{GROUPS} names another archive or panel")
    out.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = out / "writingPrompts.tar.gz"
        if not archive.is_file():
            urlretrieve(ARCHIVE_URL, archive)  # noqa: S310 - fixed public HTTPS address, checked by digest below
    prompts, _, by_group = test_groups(archive)
    write_jsonl(out / "prompts.jsonl", panel_rows(prompts, by_group, record["groups"]))
    if file_sha256(out / "prompts.jsonl") != FINAL_PANEL_SHA256:
        raise ValueError("the rebuilt panel differs from the sealed one")
    write_json(out / "manifest.json", record["manifest"])
    return out / "prompts.jsonl"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--archive", type=Path, help="an already downloaded copy of the archive")
    args = cli.parse_args()
    print(build(args.out, args.archive))  # noqa: T201
