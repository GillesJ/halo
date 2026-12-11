import ast
import importlib.util
import itertools
import json
import os
import threading
from pathlib import Path

import deploy_demo
import httpx
import pytest
import writeup
from answer_stream import stream_view
from demo_brief import (
    BRIEF_LIMIT,
    FIELDS,
    GALLERY_DRAWS,
    PICK_BRIEFS_PATH,
    PICK_DRAWS,
    HourlyLimit,
    check_brief,
    fill,
    gallery_probes,
    load_templates,
    pick_probes,
    placeholders,
)
from demo_budget import BOOT_SECONDS, LEDGER_FILE, STEP_SECONDS, Budget, month
from demo_page import FAIL_LABEL, PASS_LABEL, PASS_MARGIN, replay_frames, verdict
from deploy_demo import (
    DATA,
    GALLERY,
    GRADIO_VERSION,
    HERE,
    LITE_SOURCE,
    PICKS,
    SPACE_SOURCE,
    assemble,
    lite_card,
    local_imports,
    qualifying,
)
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from sample_search import RESULTS, SAMPLES, reading

THINKING = "<|content_thinking|>secret plan<|end_message|>"
VISIBLE = "<|message_model|><|content_text|>line one\n\nline two<|end_message|>"
EOS = "<|content_model_end_sampling|>"


def _ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def test_every_template_fills_from_its_example_with_no_placeholder_left():
    templates = load_templates()
    assert len(templates) >= 8
    for template in templates.values():
        brief = fill(template, template["example"])
        assert "{" not in brief and "}" not in brief
        assert all(str(v).strip() in brief for v in template["example"].values())


def test_fill_refuses_unknown_missing_and_empty_fields():
    template = {"brief": "Write about {product} for {audience}."}
    with pytest.raises(ValueError, match="unknown"):
        fill(template, {"product": "a", "audience": "b", "tone": "c"})
    with pytest.raises(ValueError, match="missing"):
        fill(template, {"product": "a"})
    with pytest.raises(ValueError, match="empty"):
        fill(template, {"product": "a", "audience": "  "})


def test_templates_refuse_fields_outside_the_form_or_unmatched_examples(tmp_path):
    bad = {"id": "x", "title": "X", "brief": "About {colour}.", "example": {"colour": "red"}}
    (tmp_path / "t.json").write_text(json.dumps([bad]))
    with pytest.raises(ValueError, match="fields"):
        load_templates(tmp_path / "t.json")
    unmatched = {"id": "y", "title": "Y", "brief": "About {product}.", "example": {"product": "a", "tone": "b"}}
    (tmp_path / "t.json").write_text(json.dumps([unmatched]))
    with pytest.raises(ValueError, match="fields"):
        load_templates(tmp_path / "t.json")
    assert placeholders("A {product} for {audience}") == ["product", "audience"]
    assert set(FIELDS) >= {f for t in load_templates().values() for f in placeholders(t["brief"])}


def test_brief_cap_and_empty_brief():
    assert check_brief("  write  ") == "write"
    assert len(check_brief("x" * BRIEF_LIMIT)) == BRIEF_LIMIT
    with pytest.raises(ValueError, match="characters"):
        check_brief("x" * (BRIEF_LIMIT + 1))
    with pytest.raises(ValueError, match="empty"):
        check_brief(" \n ")


def test_gallery_probes_cover_every_template_per_draw_with_distinct_ids():
    templates = load_templates()
    probes = gallery_probes(templates)
    assert len(probes) == len(templates) * GALLERY_DRAWS
    assert len({p["id"] for p in probes}) == len(probes)
    assert {p["template"] for p in probes} == set(templates)


def test_hourly_limit_refuses_the_eleventh_call_and_recovers_after_the_window():
    now = [0.0]
    limit = HourlyLimit(limit=10, window=3600.0, clock=lambda: now[0])
    assert all(limit.allow("a") for _ in range(10))
    assert not limit.allow("a")
    assert limit.allow("b")
    now[0] = 3599.0
    assert not limit.allow("a")
    now[0] = 3600.0
    assert limit.allow("a")


def test_stream_view_never_shows_reasoning(tokenizer):
    ids = _ids(tokenizer, THINKING + VISIBLE + EOS)
    states = []
    for end in range(1, len(ids) + 1):
        text, _, state = stream_view(tokenizer, ids[:end], 4096, end == len(ids))
        assert "secret" not in text and "plan" not in text
        states.append(state)
    assert states[0] == "thinking"
    assert "writing" in states
    assert states[-1] == "done"
    assert text == "line one\n\nline two"


def test_stream_view_flags_a_budget_cut_and_a_malformed_answer(tokenizer):
    cut = _ids(tokenizer, THINKING + "<|message_model|><|content_text|>line one")
    text, _, state = stream_view(tokenizer, cut, len(cut), True)
    assert (text, state) == ("line one", "cut")
    malformed = _ids(tokenizer, "line one" + EOS)
    assert stream_view(tokenizer, malformed, 4096, True)[2] == "parse_error"


@pytest.mark.parametrize("app", [SPACE_SOURCE / "app.py", LITE_SOURCE / "app.py"])
def test_the_pages_import_no_model_stack(app):
    """A page serves before any model loads, and the free page on CPU at all, only while its module-level imports stay
    clear of the model stack."""
    roots = set()
    for source in [app, *(HERE / f"{m}.py" for m in local_imports(app))]:
        for node in ast.parse(source.read_text()).body:
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
    assert not roots & {"torch", "transformers", "vllm", "writer"}


def test_lite_folder_holds_its_modules_and_data_and_a_gradio_card(tmp_path):
    folder = assemble(tmp_path / "lite", "someone/model", source=LITE_SOURCE, readme=lite_card)
    assert {"app", "demo_page"} <= {p.stem for p in folder.glob("*.py")}
    assert "writer" not in {p.stem for p in folder.glob("*.py")}
    assert all((folder / name).is_file() for name in (*DATA, GALLERY.name, PICKS.name))
    readme = (folder / "README.md").read_text()
    assert '\nsdk: "gradio"\n' in readme and f'sdk_version: "{GRADIO_VERSION}"' in readme


def test_the_free_page_runs_the_gradio_of_the_gpu_image():
    assert f"gradio=={GRADIO_VERSION}" in (SPACE_SOURCE / "Dockerfile").read_text()


def test_recorded_answers_are_the_logged_first_replays():
    """The free page replays exactly what the GPU Space wrote in the deciding test, seed for seed."""
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    logged = {(r["seed"], r["text"]) for r in rows if r["stage"] == "confirm" and r["replay"] == 0}
    for sample in json.loads(SAMPLES.read_text(encoding="utf-8"))["samples"]:
        assert [a["seed"] for a in sample["answers"]] == sample["seeds"]
        assert [a["margin"] for a in sample["answers"]] == sample["margins"]
        assert sum(a["passes"] for a in sample["answers"]) == sample["passes"]
        assert all((a["seed"], a["text"]) in logged for a in sample["answers"])


def test_replay_ends_on_the_whole_text_and_only_grows():
    text = "Line one.\n\nLine  two, with   spaces.\n- a list item"
    for ticks in (1, 3, 90):
        frames = replay_frames(text, ticks)
        assert frames[-1] == text and len(frames) <= ticks
        assert all(b.startswith(a) and len(b) > len(a) for a, b in itertools.pairwise(frames))


def test_space_folder_holds_every_module_its_files_import(tmp_path):
    gallery, picks = tmp_path / "gallery.json", tmp_path / "picks.json"
    gallery.write_text("{}")
    picks.write_text("{}")
    folder = assemble(tmp_path / "space", "someone/model", gallery, picks)
    names = {p.stem for p in folder.glob("*.py")}
    for path in folder.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (SPACE_SOURCE.parent / f"{node.module}.py").exists()
            ):
                assert node.module in names, f"{path.name} imports {node.module}"
    assert {"app", "writer", "demo_brief", "generate", "shade_detector", "shade_scoring"} <= names
    assert set(local_imports(SPACE_SOURCE / "app.py")) <= names
    assert all((folder / name).is_file() for name in (*DATA, GALLERY.name, PICKS.name))
    assert (folder / "README.md").read_text().startswith("---\ntitle:")
    assert "someone/model" in (folder / "README.md").read_text()


def _pair(pair_id, vanilla, run_a):
    return {"id": pair_id, "vanilla": {"margin": vanilla}, "runA": {"margin": run_a}}


def test_only_pairs_where_run_a_passes_and_vanilla_does_not_qualify(tmp_path, monkeypatch):
    found = {
        "pass_margin": 9.0,
        "summary": {},
        "examples": [
            _pair("a", 12.0, 8.5),
            _pair("b", None, 9.0),
            _pair("c", 8.0, 7.0),
            _pair("d", 12.0, 9.5),
            _pair("e", 12.0, None),
        ],
    }
    assert [e["id"] for e in qualifying(found)] == ["a", "b"]
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(found))
    monkeypatch.setattr(deploy_demo, "CANDIDATES", candidates)
    monkeypatch.setattr(deploy_demo, "PICKS", tmp_path / "picks.json")
    with pytest.raises(ValueError, match="'c'"):
        deploy_demo.pick(["a", "c"])
    with pytest.raises(ValueError):
        deploy_demo.pick(["a", "a"])
    deploy_demo.pick(["b", "a"])
    picked = json.loads((tmp_path / "picks.json").read_text())
    assert [e["id"] for e in picked["examples"]] == ["b", "a"]
    assert (picked["pairs"], picked["qualifying"]) == (5, 2)


def test_pick_probes_number_every_brief_and_draw():
    templates = load_templates()
    probes = pick_probes(templates)
    briefs = json.loads(PICK_BRIEFS_PATH.read_text())
    assert len(probes) == (len(templates) + len(briefs)) * PICK_DRAWS
    assert len({p["id"] for p in probes}) == len(probes)
    first = [p for p in probes if p["brief_id"] == "pick-product-page-0"]
    assert [p["prompt"] for p in first] == [fill(templates["product-page"], templates["product-page"]["example"])] * 6


def test_search_reads_margin_and_seed_from_the_write_status():
    line = "GPTTrace margin **8.12**: reads as human at the 9.28 cut (lower is more human). 230 words. Seed 42."
    assert reading(line) == (8.12, 42)
    assert reading("The answer did not finish (cut). Seed 7.") == (None, 7)
    assert reading("GPTTrace needs at least 150 words; this answer has 90. 90 words. Seed 3.") == (None, 3)
    with pytest.raises(ValueError):
        reading("GPTTrace margin **8.12**: reads as human.")


class _Hub:
    """The three Hub calls of ``Budget``, against a local ledger file."""

    def __init__(self, folder, fail=0, hidden=()):
        self.ledger, self.fail, self.paused, self.hidden = folder / LEDGER_FILE, fail, [], hidden

    def space_info(self, repo):
        if repo in self.hidden:
            raise RepositoryNotFoundError(
                "not found", response=httpx.Response(404, request=httpx.Request("GET", "https://hub"))
            )

    dataset_info = space_info

    def hf_hub_download(self, repo, name, repo_type):
        if not self.ledger.exists():
            raise EntryNotFoundError("no ledger")
        return str(self.ledger)

    def upload_file(self, path_or_fileobj, **_):
        if self.fail:
            self.fail -= 1
            raise OSError("the Hub is down")
        self.ledger.write_bytes(path_or_fileobj)

    def pause_space(self, space):
        self.paused.append(space)


def _stop_after(ticks):
    """An event whose ``wait`` returns set after ``ticks`` waits."""
    stop = threading.Event()
    calls = iter(range(ticks + 1))

    def wait(_):
        return next(calls) >= ticks

    stop.wait = wait
    return stop


def test_budget_pauses_at_boot_once_the_month_is_spent(tmp_path):
    hub = _Hub(tmp_path)
    hourly = 3600 / (BOOT_SECONDS + STEP_SECONDS)  # one boot costs $1
    assert Budget(hub, "r", "s", 2.5, hourly).start()
    assert Budget(hub, "r", "s", 2.5, hourly).start()
    assert not Budget(hub, "r", "s", 2.5, hourly).start()
    assert hub.paused == ["s"]
    assert json.loads(hub.ledger.read_text()) == {month(): 3 * (BOOT_SECONDS + STEP_SECONDS)}


def test_budget_refuses_to_start_when_the_token_cannot_see_the_space(tmp_path):
    hub = _Hub(tmp_path, hidden=("s",))
    with pytest.raises(SystemExit, match="cannot see s"):
        Budget(hub, "r", "s", 100.0, 1.0).start()
    assert not hub.ledger.exists()


def test_budget_charges_each_step_ahead_and_pauses_when_spent(tmp_path):
    hub = _Hub(tmp_path)
    budget = Budget(hub, "r", "s", 10.0, 3600 / STEP_SECONDS)  # a step costs $1
    budget.charge(6 * STEP_SECONDS)
    budget.watch(_stop_after(10))
    assert json.loads(hub.ledger.read_text()) == {month(): 10 * STEP_SECONDS}
    assert hub.paused == ["s"]


def test_budget_keeps_what_a_failed_save_owed_and_exits_after_repeated_failures(tmp_path, monkeypatch):
    hub = _Hub(tmp_path, fail=2)
    budget = Budget(hub, "r", "s", 100.0, 1.0)
    budget.watch(_stop_after(3))
    assert json.loads(hub.ledger.read_text()) == {month(): 3 * STEP_SECONDS}
    exits = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code) or (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit):
        Budget(_Hub(tmp_path / "x", fail=3), "r", "s", 100.0, 1.0).watch(_stop_after(5))
    assert exits == [1]


def test_publish_opens_the_models_the_data_and_both_spaces(monkeypatch):
    opened = []

    class Api:
        def update_repo_settings(self, repo, private, repo_type):
            opened.append((repo, private, repo_type))

    monkeypatch.setattr(deploy_demo, "hub", lambda: (Api(), "someone"))
    monkeypatch.setattr(deploy_demo, "status", lambda: None)
    deploy_demo.publish()
    assert opened == [
        *((f"someone/{name}", False, "model") for name in deploy_demo.MODEL_NAMES.values()),
        (f"someone/{deploy_demo.DATASET_NAME}", False, "dataset"),
        (f"someone/{deploy_demo.TRAJECTORIES_NAME}", False, "dataset"),
        (f"someone/{deploy_demo.LITE_NAME}", False, "space"),
        (f"someone/{deploy_demo.SPACE_NAME}", False, "space"),
    ]


def test_the_free_page_and_card_name_the_competition_and_lead_and_link_the_live_demo_from_a_variable(tmp_path):
    folder = assemble(tmp_path / "lite", "someone/model", source=LITE_SOURCE, readme=lite_card)
    readme = (folder / "README.md").read_text()
    sources = readme + (folder / "app.py").read_text() + (folder / "demo_page.py").read_text()
    assert "White Circle Halo Competition" in readme and "Team lead: @" in readme and "## Platforms used" in readme
    assert 'os.environ.get("DEMO_FULL_SPACE"' in sources and writeup.LIVE_DEMO_URL in readme
    assert writeup.LIVE_DEMO_URL.endswith(
        f"/spaces/{writeup.REPOS['step-875'].split('/')[0]}/{deploy_demo.SPACE_NAME}"
    )
    assert (folder / deploy_demo.CHART).read_text().startswith("<svg")


def test_each_model_card_lists_only_the_adapters_its_release_holds():
    stage1, stage2 = (deploy_demo.model_card(release, "someone/page") for release in ("stage-1", "stage-2"))
    assert "adapter/parent/" not in stage1 and "competition reruns" in stage1
    assert "adapter/parent/" in stage2 and "demo's answers" in stage2
    for card in (stage1, stage2):
        assert "huggingface.co/spaces/someone/page" in card and writeup.LIVE_DEMO_URL in card


def test_every_demo_page_shows_the_same_pass_and_fail_label_and_the_search_still_reads_the_live_status():
    assert verdict(PASS_MARGIN) == f"**{PASS_LABEL}**" == "**✅ PASS: NOT AI**"
    assert verdict(PASS_MARGIN + 0.01) == f"**{FAIL_LABEL}**" == "**❌ FAIL: AI DETECTED**"
    spec = importlib.util.spec_from_file_location(
        "offline_demo_space", Path(__file__).parent / "demo_space" / "app.py"
    )
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    passed, failed = live.margin_line(PASS_MARGIN - 1, 300), live.margin_line(PASS_MARGIN + 1, 300)
    assert PASS_LABEL in passed and FAIL_LABEL in failed
    assert reading(f"{passed} 300 words. Seed 5.") == (round(PASS_MARGIN - 1, 2), 5)


def test_the_pitch_line_carries_stage_one_pass_rates_and_the_space_description_fits_its_limit():
    before, after = writeup.headline()
    assert (
        writeup.usp().startswith("**Sick of AI slop?**")
        and f"pass {after}" in writeup.usp()
        and before in writeup.usp()
    )
    line = next(x for x in deploy_demo.lite_card("x/y").splitlines() if x.startswith("short_description:"))
    assert after in line and len(line.split(":", 1)[1].strip().strip("'\"")) <= 60
