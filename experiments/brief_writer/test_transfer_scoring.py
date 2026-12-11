import json
from pathlib import Path

import pytest
from detectors import DETECTOR_REVISIONS
from records import file_sha256, json_digest
from transfer_scoring import content_windows, threshold

HERE = Path(__file__).parent


def test_window_tail_and_human_threshold():
    assert list(content_windows(513, 512)) == [(0, 511), (511, 513)]
    for n in (2, 510, 512, 513, 1024, 1025):
        spans = list(content_windows(n, 512))
        assert [i for start, end in spans for i in range(start, end)] == list(range(n))
        assert all(2 <= end - start <= 512 for start, end in spans)
    rows = [{"status": "ok", "score": i} for i in range(1000)]
    rows.append({"status": "too_short", "score": None})
    assert threshold(rows, 0.05) == 949
    assert threshold(rows, 0.01) == 989


@pytest.mark.parametrize("name", ["conpara", "binoculars"])
def test_reading_protocol_matches_the_committed_human_cuts(name):
    protocol = json_digest(
        [DETECTOR_REVISIONS[name], file_sha256(HERE / "transfer_scoring.py"), file_sha256(HERE / "detectors.py")]
    )
    assert protocol == json.loads((HERE / "final-thresholds" / f"{name}.json").read_bytes())["protocol"]
