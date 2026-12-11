import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("modal", reason="artifact downloads run in the host Modal environment")
import pull_training  # noqa: E402


def test_failed_download_preserves_previous_predictions(monkeypatch, tmp_path):
    monkeypatch.setattr(pull_training, "LOCAL", tmp_path)
    path = Path("full/sft/development-17/answers.jsonl")
    volume = Mock()
    volume.read_file.return_value = [b"old"]
    target = pull_training.download(volume, path, hashlib.sha256(b"old").hexdigest())
    volume.read_file.return_value = [b"truncated"]
    with pytest.raises(ValueError, match="receipt"):
        pull_training.download(volume, path, hashlib.sha256(b"complete").hexdigest())
    assert target.read_bytes() == b"old"
