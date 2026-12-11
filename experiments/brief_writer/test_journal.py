import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from journal import Journal


def test_reuse_verifies_and_copies_once(tmp_path):
    commits = []
    original = Journal(tmp_path / "smoke", commit=lambda: commits.append("smoke"))
    key = {"id": "test/29", "settings": {"temperature": 0.7, "seed": 17}}
    equivalent = {"settings": {"seed": 17, "temperature": 0.7}, "id": "test/29"}
    assert original.compute("writer", key, lambda: {"text": "first"}) == {"text": "first"}
    current = Journal(tmp_path / "development", commit=lambda: commits.append("development"), reuse=original.root)
    assert not current.root.exists()

    def fail():
        pytest.fail("computed an existing item")

    assert current.compute("writer", equivalent, fail) == {"text": "first"}
    assert current.compute("writer", key, fail) == {"text": "first"}
    assert list(current.entries()) == [("writer", key, {"text": "first"})]
    assert commits == ["smoke", "development"]

    record = next(original.root.glob("*/*.json"))
    fields = json.loads(record.read_text())
    fields["value"]["text"] = "changed"
    record.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="corrupt"):
        list(original.entries())
    other = Journal(tmp_path / "retry", reuse=original.root)
    with pytest.raises(ValueError, match="corrupt"):
        other.compute("writer", key, fail)
    assert current.compute("writer", key, fail) == {"text": "first"}
    local = next(current.root.glob("*/*.json"))
    local.rename(local.with_name("0000.json"))
    with pytest.raises(ValueError, match="mismatched"):
        list(current.entries())


@pytest.mark.parametrize("restart", [False, True])
def test_interrupted_work_and_failed_volume_commit(tmp_path, restart):
    commits = []

    def commit():
        commits.append(len(commits))
        if len(commits) == 1:
            raise RuntimeError("volume interruption")

    journal = Journal(tmp_path, commit=commit)
    key = {"id": "i"}
    with pytest.raises(ZeroDivisionError):
        journal.compute("critic", key, lambda: 1 / 0)
    assert list(journal.entries()) == [] and commits == []
    with pytest.raises(RuntimeError, match="volume"):
        journal.compute("critic", key, lambda: {"rating": 6})
    if restart:
        journal = Journal(tmp_path, commit=commit)
    assert journal.compute("critic", key, lambda: pytest.fail("lost saved rating")) == {"rating": 6}
    assert len(commits) == 2
    with pytest.raises(TypeError, match="JSON object"):
        journal.compute("critic", {"id": "other"}, lambda: [])
    with pytest.raises(ValueError, match="stage"):
        journal.compute("../bad", key, lambda: {})


def test_concurrent_local_writers_evaluate_one_item_once(tmp_path):
    started, release = Event(), Event()
    made = []

    def work():
        made.append(True)
        started.set()
        assert release.wait(5)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(Journal(tmp_path).compute, "critic", {"id": "x"}, work)
        assert started.wait(5)
        second = pool.submit(Journal(tmp_path).compute, "critic", {"id": "x"}, work)
        release.set()
        assert first.result() == second.result() == {"ok": True}
    assert len(made) == 1
