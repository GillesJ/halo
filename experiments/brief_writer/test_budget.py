"""Offline tests of the Modal reservations and benchmark calls. All storage and calls are fixtures."""

import hashlib
import importlib.util
import json
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from budget import (
    ALLOWANCES,
    CENT,
    Receipts,
    authorize_worker,
    bind_call,
    dispatch,
    forecast,
    key,
    rate,
    seconds,
    until,
)

HERE = Path(__file__).resolve().parent


class FixtureVolume:
    collision = FileExistsError

    def __init__(self):
        self.files = {}
        self.lock = Lock()

    def read_file(self, name):
        with self.lock:
            if name not in self.files:
                raise FileNotFoundError(name)
            return [self.files[name]]

    @contextmanager
    def batch_upload(self, *, force):
        assert force is False
        pending = {}
        yield SimpleNamespace(put_file=lambda stream, name: pending.update({name: stream.read()}))
        with self.lock:
            if existing := self.files.keys() & pending.keys():
                raise self.collision(f'path "{next(iter(existing))}" already exists')
            self.files.update(pending)


@pytest.fixture
def receipts():
    return Receipts(FixtureVolume())


def test_volume_v2_server_can_return_a_generic_path_conflict(receipts):
    receipts.volume.collision = ValueError
    assert receipts.create("/claim.json", {"owner": "original"})
    assert not receipts.create("/claim.json", {"owner": "duplicate"})
    assert receipts.get("/claim.json") == {"owner": "original"}


@pytest.fixture
def runner(monkeypatch):
    sdk = MagicMock()
    sdk.App.return_value.function.side_effect = lambda **_: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", sdk)
    spec = importlib.util.spec_from_file_location("offline_modal_runner", HERE / "modal_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_allowances_cover_the_two_caps_and_startup_reserves():
    assert sum(p["total"] for p in ALLOWANCES.values()) == 2000
    assert ALLOWANCES["pilot"]["total"] == 300
    for stage, allocation in ALLOWANCES.items():
        work = sum(seconds(stage, part) * rate(part) for part in ("assets", "gpu"))
        assert work <= CENT * (allocation["assets"] + allocation["gpu"])
        assert allocation["total"] * CENT - work > 120 * (rate("assets") + rate("gpu"))


def test_concurrent_clients_and_redeployments_submit_once(receipts):
    spawn = Mock(return_value="fc-one")
    with ThreadPoolExecutor(12) as executor:
        responses = list(executor.map(lambda _: dispatch(receipts, "pilot", "assets", spawn, now=10), range(48)))
    assert set(responses) <= {None, "fc-one"}
    assert spawn.call_count == 1
    assert dispatch(Receipts(receipts.volume), "pilot", "assets", spawn, now=999999) == "fc-one"
    assert receipts.get(key("pilot", "assets", "claim"))["deadline"] == 10 + seconds("pilot", "assets")
    assert receipts.get(key("development", "assets", "claim")) is None


def test_lost_spawn_response_retains_claim_and_worker_recovers_id(receipts):
    spawn = Mock(side_effect=ConnectionError("fixture lost server response"))
    with pytest.raises(RuntimeError, match="not confirmed"):
        dispatch(receipts, "pilot", "assets", spawn, now=10)
    assert dispatch(receipts, "pilot", "assets", spawn, now=20) is None
    claim = receipts.get(key("pilot", "assets", "claim"))
    authorize_worker(receipts, "pilot", "assets", claim["token"], claim["deadline"], "fc-first")
    assert dispatch(receipts, "pilot", "assets", spawn, now=30) == "fc-first"
    assert spawn.call_count == 1
    with pytest.raises(RuntimeError, match="another Modal call"):
        bind_call(receipts, "pilot", "assets", "fc-duplicate")
    with pytest.raises(ValueError, match="matching reservation"):
        authorize_worker(receipts, "pilot", "assets", claim["token"], claim["deadline"] + 1, "fc-first")


def test_gpu_requires_verified_assets_and_uses_same_retry_deadline(receipts):
    spawn = Mock(return_value="fc-assets")
    with pytest.raises(ValueError, match="verified CPU assets"):
        dispatch(receipts, "pilot", "gpu", spawn, now=1)
    dispatch(receipts, "pilot", "assets", spawn, now=10)
    receipts.create(key("pilot", "assets", "done"), {"finished": 11})
    spawn.return_value = "fc-gpu"
    assert dispatch(receipts, "pilot", "gpu", spawn, now=11) == "fc-gpu"
    _, token, deadline, attempt = spawn.call_args.args
    assert attempt == 0
    assert deadline == 11 + seconds("pilot", "gpu")
    for _ in range(2):
        authorize_worker(receipts, "pilot", "gpu", token, deadline, "fc-gpu")
    assert dispatch(receipts, "pilot", "gpu", spawn, now=deadline + 2) == "fc-gpu"
    with pytest.raises(TimeoutError), until(deadline):
        pytest.fail("expired retries must stop before model work")
    assert spawn.call_count == 2


def test_expired_asset_stage_cannot_spawn_and_development_needs_pilot(receipts):
    spawn = Mock(return_value="fc-assets")
    with pytest.raises(ValueError, match="completed pilot"):
        dispatch(receipts, "development", "assets", spawn, now=4)
    with pytest.raises(ValueError, match="unknown"):
        dispatch(receipts, "holdout", "assets", spawn, now=4)
    dispatch(receipts, "pilot", "assets", spawn, now=10)
    receipts.create(key("pilot", "assets", "done"), {"finished": 12})
    with pytest.raises(TimeoutError, match="expired"):
        dispatch(receipts, "pilot", "gpu", spawn, now=10 + seconds("pilot", "assets") + seconds("pilot", "gpu"))
    assert receipts.get(key("pilot", "gpu", "claim")) is None
    assert spawn.call_count == 1


def test_os_timer_stops_a_stalled_worker():
    code = "import time; from budget import until\nwith until(time.time()+0.1): time.sleep(20)"
    proc = subprocess.run([sys.executable, "-c", code], cwd=HERE, check=False, timeout=5)
    assert proc.returncode == -signal.SIGALRM


def test_cli_approval_and_help_do_not_contact_provider(runner, monkeypatch):
    provider = Mock(side_effect=AssertionError("unexpected provider access"))
    monkeypatch.setattr(runner, "volume", provider)
    for args, code in [(["--help"], 0), (["development"], 2), (["holdout"], 2)]:
        with pytest.raises(SystemExit) as exc:
            runner.cli(args)
        assert exc.value.code == code
    provider.assert_not_called()


def test_cpu_grader_mounts_the_saved_predictions_and_assets(runner):
    cpu_worker = runner.app.function.call_args_list[0]
    assert set(cpu_worker.kwargs["volumes"]) == {runner.ASSETS, runner.RESULTS}


def test_scoring_requires_writer_receipt_and_matching_answers(runner, receipts, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    stage = runner.WRITER_DEVELOPMENT
    with pytest.raises(ValueError, match="requires completed"):
        runner.sealed_writer_answers(receipts, stage, 8, 216)
    relative = stage + "/profile-8"
    run = tmp_path / relative
    run.mkdir(parents=True)
    answers = run / "answers.jsonl"
    answers.write_text("verified writer bytes")
    metrics = {"assigned": 216, "completed": 216, "answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest()}
    path = run / "writer-metrics.json"
    path.write_text(json.dumps(metrics))
    receipts.create("/vllm-development-plan.json", {"profile": 8})
    receipts.create(
        key(runner.WRITER_DEVELOPMENT, "gpu", "done"),
        {"metrics_sha256": {"8": hashlib.sha256(path.read_bytes()).hexdigest()}},
    )
    assert runner.sealed_writer_answers(receipts, stage, 8, 216) == answers
    answers.write_text("different predictions")
    with pytest.raises(ValueError, match="answers differ"):
        runner.sealed_writer_answers(receipts, stage, 8, 216)


@pytest.fixture
def vllm_runner(monkeypatch):
    sdk = MagicMock()
    sdk.App.return_value.function.side_effect = lambda **_: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", sdk)
    spec = importlib.util.spec_from_file_location("offline_modal_vllm", HERE / "modal_vllm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vllm_launch_requires_explicit_development_profile_and_approval(vllm_runner, monkeypatch):
    lookup = Mock(side_effect=AssertionError("unexpected provider access"))
    monkeypatch.setattr(vllm_runner, "volume", lookup)
    for args, code in ((["--help"], 0), (["development", "--profile", "8"], 2), (["holdout"], 2)):
        with pytest.raises(SystemExit) as exc:
            vllm_runner.cli(args)
        assert exc.value.code == code
    lookup.assert_not_called()


def test_baseline_stage_budget_and_ifeval_arguments(vllm_runner):
    stages = (vllm_runner.DEVELOPMENT, vllm_runner.IFEVAL, "vllm-scoring", "vllm-ifeval-grade")
    assert sum(vllm_runner.WRITER_ALLOWANCES[stage]["total"] for stage in stages) == 1700
    for stage in stages:
        allowance = vllm_runner.WRITER_ALLOWANCES[stage]
        for part in {"assets", "gpu"} & allowance.keys():
            assert (seconds(stage, part) + 120) * rate(part) <= allowance["total"] * CENT
    args = vllm_runner.writer_args(vllm_runner.IFEVAL, 8)
    assert args[args.index("--suite") + 1] == "ifeval"
    assert args[args.index("--data") + 1].endswith("/ifeval")
    assert "--pilot-batch-size" not in args
    assert vllm_runner.ASSIGNMENT_COUNTS[vllm_runner.IFEVAL] == 541


def test_vllm_admission_requires_complete_sealed_fast_smoke(vllm_runner, receipts):
    profile = 8
    smoke_key = key(vllm_runner.SMOKE, "gpu", "done")
    metrics_path = f"/{vllm_runner.profile_dir(vllm_runner.SMOKE, profile)}/writer-metrics.json"
    with pytest.raises(ValueError, match="requires a completed vLLM smoke"):
        vllm_runner.admission(receipts, profile)
    metrics = {
        "assigned": 24,
        "completed": 24,
        "load_seconds": 40,
        "warmup_seconds": 15,
        "generation_seconds": 200,
        "journal_seconds": 2,
        "wall_seconds": 260,
        "generated_tokens": 30_000,
    }
    assert receipts.create(metrics_path, metrics)
    digest = hashlib.sha256(receipts.volume.files[metrics_path]).hexdigest()
    assert receipts.create(smoke_key, {"image": vllm_runner.IMAGE, "metrics_sha256": {"8": digest}})
    admission = vllm_runner.admission(receipts, profile)
    assert admission == {
        "profile": 8,
        "smoke_metrics_sha256": digest,
        "observed_output_tokens_per_second": 150,
        "estimated_gpu_seconds": 2375,
        "estimated_gpu_compute_usd": 2.92,
    }
    assert vllm_runner.forecast_development({**metrics, "truncated_answers": 3})["estimated_gpu_seconds"] > 2375
    with pytest.raises(ValueError, match="below 100"):
        vllm_runner.forecast_development({**metrics, "generated_tokens": 19_999})
    receipts.volume.files[metrics_path] = b"{}"
    with pytest.raises(ValueError, match="differs from the completion receipt"):
        vllm_runner.admission(receipts, profile)


@pytest.mark.parametrize("stage_name", ["PILOT", "SMOKE"])
def test_vllm_small_stage_budget_and_retry_deadline(vllm_runner, receipts, stage_name):
    stage = getattr(vllm_runner, stage_name)
    reserve = vllm_runner.WRITER_ALLOWANCES[stage]
    assert reserve["total"] == 300
    assert (seconds(stage, "gpu") + 120) * rate("gpu") <= reserve["total"] * CENT
    spawn = Mock(side_effect=("fc-batch", "fc-retry"))
    assert dispatch(receipts, stage, "gpu", spawn, now=10) == "fc-batch"
    _, _, deadline, _ = spawn.call_args.args
    assert dispatch(receipts, stage, "gpu", spawn, now=50, poll=lambda _: {"status": "failed"}) == "fc-retry"
    assert spawn.call_args.args[2] == deadline
    with pytest.raises(TimeoutError):
        dispatch(receipts, stage, "gpu", spawn, now=deadline, poll=lambda _: {"status": "failed"})
    assert spawn.call_count == 2


def test_vllm_pilot_runs_only_one_eight_sequence_profile(vllm_runner, receipts, monkeypatch, tmp_path, capsys):
    stage = vllm_runner.PILOT
    deadline = int(time.time()) + 60
    claim = {"token": "test-claim", "deadline": deadline, "started": deadline - 61}
    receipts.create(key(stage, "gpu", "claim"), claim)
    receipts.volume.reload = Mock()
    receipts.volume.commit = Mock()
    monkeypatch.setattr(vllm_runner, "BENCH", tmp_path)
    monkeypatch.setattr(vllm_runner, "volume", lambda _: receipts.volume)
    monkeypatch.setattr(vllm_runner, "verify_writer_cache", Mock())
    monkeypatch.setitem(sys.modules, "loguru", SimpleNamespace(logger=Mock()))
    monkeypatch.chdir(tmp_path)
    sys.modules["modal"].current_function_call_id.return_value = "fc-pilot"
    args = vllm_runner.writer_args(stage, 8)
    assert args[args.index("--suite") + 1] == "smoke"
    assert args[args.index("--max-num-seqs") + 1] == "8"
    assert args[args.index("--pilot-batch-size") + 1] == "8"
    assert args[args.index("--out") + 1].endswith("vllm-pilot/profile-8")
    assert vllm_runner.ASSIGNMENT_COUNTS[stage] == 16
    metrics_path = "/vllm-pilot/profile-8/writer-metrics.json"
    metrics = {"assigned": 16, "completed": 16, "computed_batches": 2}
    receipts.create(metrics_path, metrics)
    digest = hashlib.sha256(receipts.volume.files[metrics_path]).hexdigest()
    profile = Mock(return_value=digest)
    monkeypatch.setattr(vllm_runner, "run_profile", profile)
    result = vllm_runner.writer_pilot(stage, claim["token"], deadline, 0)
    profile.assert_called_once_with(stage, 8, deadline, receipts.volume.commit)
    assert result["metrics_sha256"] == {"8": digest}
    assert result["timing"]["dispatch_to_worker_seconds"] > 0
    vllm_runner.cli(["status", "pilot"])
    observed = json.loads(capsys.readouterr().out)
    assert observed["profiles"] == {"8": metrics}
    assert observed["timing"] == result["timing"]
    assert observed["status"] == "complete"
    assert observed["compute_cap_usd"] == 3


def test_vllm_profiles_use_fresh_processes_and_durable_commits(vllm_runner, monkeypatch, tmp_path):
    monkeypatch.setattr(vllm_runner, "RESULTS", tmp_path)
    monkeypatch.chdir(tmp_path)  # ``python -c`` puts the working directory ahead of PYTHONPATH
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{HERE}")
    (tmp_path / "generate_vllm.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "def main(args, *, commit):\n"
        "    out = Path(args[args.index('--out') + 1])\n"
        "    out.mkdir(parents=True)\n"
        "    progress = {'completed': 24, 'assigned': 24, 'process': os.getpid()}\n"
        "    (out / 'writer-progress.json').write_text(json.dumps(progress))\n"
        "    commit()\n"
        "    (out / 'writer-metrics.json').write_text(json.dumps(progress))\n"
        "    commit()\n"
    )
    child_pids = []
    for profile in vllm_runner.PROFILES:
        folder = tmp_path / vllm_runner.profile_dir(vllm_runner.SMOKE, profile)
        commits = []

        def commit(folder=folder, commits=commits):
            commits.append((folder.is_dir(), (folder / "writer-metrics.json").exists()))

        digest = vllm_runner.run_profile(vllm_runner.SMOKE, profile, time.time() + 10, commit)
        assert digest == hashlib.sha256((folder / "writer-metrics.json").read_bytes()).hexdigest()
        assert commits == [(True, False), (True, True)]
        child_pids.append(json.loads((folder / "writer-metrics.json").read_bytes())["process"])
    assert len(set(child_pids)) == len(vllm_runner.PROFILES)


def test_status_before_deployment_does_not_create_the_results_volume(runner, monkeypatch, capsys):
    class MissingVolume(Exception):
        pass

    sys.modules["modal"].exception = SimpleNamespace(NotFoundError=MissingVolume)
    cold = MagicMock()
    cold.read_file.side_effect = MissingVolume
    lookup = Mock(return_value=cold)
    monkeypatch.setattr(runner, "volume", lookup)
    runner.cli(["status"])
    lookup.assert_called_once_with(runner.RESULTS_VOLUME)
    assert json.loads(capsys.readouterr().out)["status"] == "results_volume_not_created"
    cold.batch_upload.assert_not_called()


def test_evaluator_arguments_preserve_existing_work_and_have_no_holdout(runner, monkeypatch, tmp_path):
    evaluate = Mock()
    monkeypatch.setitem(sys.modules, "evaluate", SimpleNamespace(main=evaluate))
    out, pilot = tmp_path / "smoke", tmp_path / "pilot"
    commit = Mock()
    runner.run_suite("smoke", "tellmeastory", pilot, None, commit)
    assert evaluate.call_args.args[0] == [
        "--data",
        "/mnt/assets/data-v3",
        "--cache",
        "/mnt/assets/sources",
        "--suite",
        "smoke",
        "--source",
        "tellmeastory",
        "--seed",
        "17",
        "--out",
        str(pilot),
    ]
    assert evaluate.call_args.kwargs == {"commit": commit}
    out.mkdir()
    runner.run_suite("smoke", "all", out, pilot, commit)
    assert evaluate.call_args.args[0][-3:] == ["--resume", "--reuse-from", str(pilot)]


def test_completed_pilot_stops_before_other_suites(runner, receipts, monkeypatch, tmp_path):
    deadline = int(time.time()) + 60
    token = "fixture"
    receipts.create(key("pilot", "gpu", "claim"), {"token": token, "deadline": deadline, "started": deadline - 60})
    monkeypatch.setattr(runner, "BENCH", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "PILOT_RUN", tmp_path / "pilot")
    receipts.volume.reload = Mock()
    receipts.volume.commit = Mock()
    monkeypatch.setattr(runner, "volume", lambda _: receipts.volume)
    monkeypatch.setitem(sys.modules, "assets", SimpleNamespace(verify_assets=Mock()))
    sys.modules["modal"].current_function_call_id.return_value = "fc-gpu"
    monkeypatch.chdir(tmp_path)
    calls = []

    def evaluate(suite, source, out, reuse, commit):
        calls.append((suite, source, out, reuse))
        out.mkdir()
        (out / "complete.json").write_text("{}")
        commit()

    monkeypatch.setattr(runner, "run_suite", evaluate)
    result = runner.evaluate_stage("pilot", token, deadline, 0)
    assert calls == [("smoke", "tellmeastory", tmp_path / "pilot", None)]
    assert result["run"] == "pilot"
    assert runner.evaluate_stage("pilot", token, deadline, 0) == result
    assert len(calls) == 1
    assert receipts.get(key("development", "assets", "claim")) is None


@pytest.mark.parametrize("part", ["assets", "gpu"])
def test_confirmed_terminal_retry_reuses_absolute_budget_and_rejects_stale_call(receipts, part):
    if part == "gpu":
        dispatch(receipts, "pilot", "assets", Mock(return_value="fc-assets"), now=5)
        receipts.create(key("pilot", "assets", "done"), {"finished": 6})
    spawn = Mock(side_effect=["fc-first", "fc-retry"])
    dispatch(receipts, "pilot", part, spawn, now=10)
    _, original, deadline, _ = spawn.call_args.args

    def poll(call):
        return {"status": "failed" if call == "fc-first" else "in_flight"}

    with ThreadPoolExecutor(8) as executor:
        responses = list(
            executor.map(lambda _: dispatch(receipts, "pilot", part, spawn, poll=poll, now=20), range(32))
        )
    assert set(responses) <= {None, "fc-retry"}
    _, retry, bound, attempt = spawn.call_args.args
    assert (bound, attempt, spawn.call_count) == (deadline, 1, 2)
    authorize_worker(receipts, "pilot", part, retry, bound, "fc-retry", 1)
    with pytest.raises(ValueError, match="matching reservation"):
        authorize_worker(receipts, "pilot", part, original, deadline, "fc-first", 0)
    with pytest.raises(TimeoutError, match="expired"):
        dispatch(receipts, "pilot", part, spawn, poll=lambda _: {"status": "failed"}, now=deadline)
    assert spawn.call_count == 2


@pytest.mark.parametrize(
    "current", ["in_flight", "unconfirmed", "call_result_expired", "returned_without_completion_receipt"]
)
def test_pending_and_ambiguous_calls_only_reconnect(receipts, current):
    spawn = Mock(return_value="fc-first")
    dispatch(receipts, "pilot", "assets", spawn, now=10)
    assert dispatch(receipts, "pilot", "assets", spawn, poll=lambda _: {"status": current}, now=20) == "fc-first"
    assert spawn.call_count == 1


def test_verified_cpu_can_handoff_after_its_own_deadline(receipts):
    spawn = Mock(return_value="fc-assets")
    dispatch(receipts, "pilot", "assets", spawn, now=10)
    receipts.create(key("pilot", "assets", "done"), {"finished": 20})
    cpu_deadline = 10 + seconds("pilot", "assets")
    assert dispatch(receipts, "pilot", "gpu", Mock(return_value="fc-gpu"), now=cpu_deadline + 100) == "fc-gpu"
    assert receipts.get(key("pilot", "gpu", "claim"))["deadline"] == cpu_deadline + seconds("pilot", "gpu")


def test_status_preserves_call_history_and_verifies_report_bytes(runner, receipts, monkeypatch):
    spawn = Mock(side_effect=["fc-1", "fc-2"])
    dispatch(receipts, "pilot", "assets", spawn, now=10)
    dispatch(receipts, "pilot", "assets", spawn, now=11, poll=lambda _: {"status": "failed"})
    monkeypatch.setattr(runner, "call_status", lambda _: {"status": "unconfirmed"})
    result = runner.status(receipts, "pilot")
    assert result["assets"]["calls"] == ["fc-1", "fc-2"]
    assert result["assets"]["status"] == "unconfirmed" and result["gpu"]["status"] == "unsubmitted"
    with pytest.raises(ValueError, match="no completed report"):
        runner.read_report(receipts, "pilot")
    report = b"fixture report\n"
    receipts.volume.files["/pilot/report.md"] = report
    receipts.create("/pilot/complete.json", {"files": {"report.md": hashlib.sha256(report).hexdigest()}})
    assert runner.read_report(receipts, "pilot") == report.decode()
    receipts.volume.files["/pilot/report.md"] = b"changed"
    with pytest.raises(ValueError, match="differs"):
        runner.read_report(receipts, "pilot")


def test_call_result_types_distinguish_terminal_failures_from_polling_or_transport_errors(runner):
    exceptions = SimpleNamespace(
        RemoteError=RuntimeError,
        FunctionTimeoutError=type("FunctionTimeoutError", (Exception,), {}),
        InternalFailure=type("InternalFailure", (Exception,), {}),
        OutputExpiredError=type("OutputExpired", (Exception,), {}),
    )
    sdk = sys.modules["modal"]
    sdk.exception = exceptions
    result = sdk.FunctionCall.from_id.return_value.get
    for exc, expected in [
        (TimeoutError(), "in_flight"),
        (ConnectionError(), "unconfirmed"),
        (exceptions.RemoteError("bad input"), "failed"),
        (exceptions.InternalFailure(), "failed"),
        (exceptions.FunctionTimeoutError(), "failed"),
        (exceptions.OutputExpiredError(), "call_result_expired"),
    ]:
        result.side_effect = exc
        assert runner.call_status("fc-1")["status"] == expected


def test_completed_cpu_client_dispatches_gpu_without_restarting_assets(runner, receipts, monkeypatch):
    now = int(time.time())
    dispatch(receipts, "pilot", "assets", Mock(return_value="fc-assets"), now=now)
    receipts.create(key("pilot", "assets", "done"), {"finished": now})
    monkeypatch.setattr(runner, "volume", lambda _: receipts.volume)
    spawn = Mock(return_value="fc-gpu")
    named = Mock(return_value=spawn)
    monkeypatch.setattr(runner, "spawn_named", named)
    monkeypatch.setattr(runner, "call_status", lambda _: {"status": "in_flight"})
    runner.cli(["pilot"])
    runner.cli(["pilot"])
    assert [c.args for c in named.call_args_list] == [("evaluate_stage",), ("evaluate_stage",)]
    assert spawn.call_count == 1


def test_cpu_checkpoints_shards_then_commits_the_verified_ready_receipt(runner, receipts, monkeypatch, tmp_path):
    deadline = int(time.time()) + 60
    dispatch(receipts, "pilot", "assets", Mock(return_value="fc-assets"), now=deadline - seconds("pilot", "assets"))
    claim = receipts.get(key("pilot", "assets", "claim"))
    events = []
    asset_volume = SimpleNamespace(commit=lambda: events.append("commit"))
    monkeypatch.setattr(
        runner, "volume", lambda name: asset_volume if name == runner.ASSETS_VOLUME else receipts.volume
    )
    monkeypatch.setattr(runner, "BENCH", tmp_path)
    monkeypatch.setattr(runner, "prepare_cleaner", lambda: None)
    monkeypatch.chdir(tmp_path)
    sys.modules["modal"].current_function_call_id.return_value = "fc-assets"

    def prepare(root, *, commit):
        events.append("shard")
        commit()

    monkeypatch.setitem(
        sys.modules, "assets", SimpleNamespace(prepare_assets=prepare, verify_assets=lambda _: events.append("verify"))
    )
    monkeypatch.setattr(runner, "spawn_named", lambda _: lambda *args: "fc-gpu")
    assert runner.cache_assets("pilot", claim["token"], deadline, 0) == "fc-gpu"
    assert events == ["shard", "commit", "verify", "commit"]
    assert receipts.get(key("pilot", "assets", "done"))


def test_forecast_uses_fresh_work_and_actual_critic_eligibility(runner, tmp_path):
    phases = [
        {
            "stage": s,
            "finished": True,
            "seconds": seconds_,
            "load_seconds": 2,
            "computed_items": count,
            "reused_items": 90,
        }
        for s, seconds_, count in [("writer", 10, 4), ("detector", 8, 4), ("critic", 18, 8)]
    ]
    panels = {"fixture": {"assigned": 8, "generation_status": {"ok": 4}, "writing_quality": {"rated": 3}}}
    prediction = forecast(phases, panels, 4)
    assert prediction["estimated_gpu_seconds"] == 35
    assert prediction["estimated_new_items"] == {"writer": 4, "detector": 4, "critic": 4}
    with pytest.raises(ValueError, match="fresh"):
        forecast([{**phases[0], "computed_items": 0}, *phases[1:]], panels, 4)
    with pytest.raises(ValueError, match="unfinished"):
        forecast([{**phases[0], "finished": False}, *phases[1:]], panels, 4)
    with pytest.raises(ValueError, match="critic coverage"):
        forecast(phases, {"f": {**panels["fixture"], "writing_quality": {"rated": 0}}}, 4)
    files = {"timing.json": {"phases": phases}, "report.json": {"datasets": panels}}
    for name, body in files.items():
        (tmp_path / name).write_text(json.dumps(body))
    digest = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in files}
    (tmp_path / "complete.json").write_text(json.dumps({"files": digest}))
    target = tmp_path / "new"
    with pytest.raises(RuntimeError, match="projects to 35s"):
        runner.check_time(tmp_path, target, 4, time.time() + 10)
    runner.check_time(tmp_path, target, 4, time.time() + 100)
    (tmp_path / "timing.json").write_text("{}")
    with pytest.raises(ValueError, match="completion receipt"):
        runner.check_time(tmp_path, target, 4, time.time() + 100)
    target.mkdir()
    (target / "request.json").write_text("{}")
    runner.check_time(tmp_path, target, 4, time.time() + 100)
