"""Run Halo DPO with a durable scalar history and a final validation pass."""

import sys
from pathlib import Path

import yaml
from paper_metrics import recording_callback

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.preference.dpo import main

if __name__ == "__main__":
    output = Path(yaml.safe_load(Path(sys.argv[1]).read_text())["output_dir"])
    with_distributed_teardown(main)([recording_callback(output.parent)])
