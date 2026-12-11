import json
from unittest.mock import Mock

import pytest

pytest.importorskip("modal", reason="the budget controller runs in the host Modal environment")
import training_control as ctl  # noqa: E402


def test_budget_rejects_spend_before_spawn(monkeypatch, tmp_path):
    function = Mock()
    monkeypatch.setattr(ctl.modal.Function, "from_name", function)
    with pytest.raises(ValueError, match="remaining"):
        ctl.submit(tmp_path / "ledger", [{"state": "failed", "charge_upper": 49}], ["train_pilot", "sft"])
    function.assert_not_called()


def test_confirmed_pilot_required_and_reservation_written_before_dispatch(monkeypatch, tmp_path):
    ledger = []
    file = tmp_path / "ledger"
    with pytest.raises(ValueError, match="prerequisite"):
        ctl.submit(file, ledger, ["train_full", "sft"])

    def spawn(method):
        stored = json.loads(file.read_bytes())
        assert stored[0]["state"] == "submitting" and stored[0]["charge_upper"] == 2.50
        return Mock(object_id="fc-test")

    remote = Mock()
    remote.spawn.side_effect = spawn
    monkeypatch.setattr(ctl.modal.Function, "from_name", lambda *a, **k: remote)
    ctl.submit(file, ledger, ["train_pilot", "sft"])
    assert json.loads(file.read_bytes())[0]["call_id"] == "fc-test"


def test_full_grade_reserves_the_timeout_used_by_modal(monkeypatch, tmp_path):
    import paper_control  # noqa: PLC0415

    calls = tmp_path / "paper/calls"
    calls.mkdir(parents=True)
    monkeypatch.setattr(paper_control, "ROOT", tmp_path)
    remote = Mock()
    monkeypatch.setattr(ctl.modal.Function, "from_name", lambda *a, **k: remote)
    args = ("full", "dpo-paper", "holdout", "29", True)

    def spawn(*received):
        assert received == args
        receipt = json.loads(next(calls.glob("*.json")).read_bytes())
        assert receipt["state"] == "submitting"
        assert receipt["reserved_usd"] == (8 * 3600 + ctl.OVERHEAD) * ctl.HOURLY / 3600
        return Mock(object_id="fc-final", get=lambda: {"report_sha256": "abc"})

    remote.with_options.return_value.spawn.side_effect = spawn
    for _ in range(2):
        result = paper_control.call(
            "grade", *args, timeout=ctl.stage_timeout("grade", *args), rate=ctl.HOURLY, application=ctl.APP
        )
        assert result["report_sha256"] == "abc"
    remote.with_options.assert_called_once_with(timeout=8 * 3600)
    remote.spawn.assert_not_called()


def test_full_preferences_require_both_quality_gate_and_hardware_pilot():
    assert set(ctl.prerequisites("train_full", "dpo")) == {
        ("generate", "full", "sft", "screen"),
        ("train_pilot", "dpo"),
    }
    with pytest.raises(ValueError):
        ctl.prerequisites("generate", "full", "sft", "outsider")


def test_direct_comparison_waits_for_both_original_writers_and_uses_its_own_pilot():
    assert ["train_full", "dpo-base"] not in list(ctl.stages())
    assert list(ctl.stages("dpo-base"))[0] == ["train_pilot", "dpo-base"]
    assert ("generate", "full", "dpo", "development") in ctl.prerequisites("train_pilot", "dpo-base")
    assert ("train_pilot", "dpo-base") in ctl.prerequisites("train_full", "dpo-base")
    assert ("generate", "full", "dpo-base", "development") in ctl.prerequisites("train_pilot", "dpo-mage")


def test_failed_prose_screen_prevents_pilot_spending(tmp_path):
    ledger = [{"key": ["prose_screen"], "state": "done", "result": {"qualifies": False}}]
    with pytest.raises(ValueError, match="training minimum"):
        ctl.submit(tmp_path / "ledger", ledger, ["train_pilot", "dpo-human"])
    assert ("train_pilot", "dpo-human") in ctl.prerequisites("train_full", "dpo-human")


def test_finalist_binds_the_first_holdout_to_measured_grades_and_one_adapter(tmp_path):
    report = {
        "inputs": {"candidate": {"17": {"report_sha256": "grade"}}},
        "observed_development_gate": False,
        "writers": {"candidate": {"adapter": {"adapter_model.safetensors": "weights"}}},
        "development": {
            "all": {"complete_unflagged": {"candidate_minus_base": 0.02}},
            "tellmeastory": {"quality": {"candidate_minus_base": 0.1}},
        },
    }
    key = ["grade", "full", "dpo-human", "development"]
    ledger = [{"key": key, "state": "done", "result": {"report_sha256": "grade"}}]
    target = tmp_path / "full/dpo-human/comparison/comparison.json"
    ctl.write_json(target, report)
    with pytest.raises(ValueError, match="no completed writer"):
        ctl.finalist(tmp_path, ledger)
    assert not (tmp_path / "full/finalist.json").exists()
    report["observed_development_gate"] = True
    ctl.write_json(target, report)
    ctl.write_json(target.parents[1] / "trained.json", {"adapter_sha256": "weights"})
    assert ctl.finalist(tmp_path, ledger) == "dpo-human"
    assert ctl.finalist(tmp_path, ledger) == "dpo-human"
    report["development"]["all"]["complete_unflagged"]["candidate_minus_base"] = 0.9
    ctl.write_json(target, report)
    with pytest.raises(ValueError, match="selected writer changed"):
        ctl.finalist(tmp_path, ledger)
    assert ctl.prerequisites("generate", "full", "vanilla", "holdout", "29") == []
    with pytest.raises(ValueError):
        ctl.prerequisites("generate", "pilot", "vanilla", "holdout")
