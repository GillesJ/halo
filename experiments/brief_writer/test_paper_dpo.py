import importlib.util
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import paper_metrics
import pytest
import train_experiment
from paper_data import GENRES, WIKINEWS, freeze, genre_of, is_validation_group, load_splits, training_source
from paper_metrics import private_project, recording_callback, scalar_history
from training_data import Overlap


def test_project_news_uses_only_the_pinned_english_annual_partitions():
    news = {
        "dataset": "malteos/wikinews",
        "language": "en",
        "subset": "en",
        "revision": WIKINEWS,
        "source_split": "2006",
    }
    assert training_source(news)
    for changed in ({"source_split": "2006-01"}, {"source_split": "2018"}, {"subset": "de"}, {"revision": "other"}):
        assert not training_source({**news, **changed})
    assert not training_source({"dataset": "milistu/amazon-esci-data", "source_split": "test"})


def test_topic_briefs_exclude_both_publisher_heldouts_and_assign_each_page_once(tmp_path, monkeypatch):
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    import topic_briefs  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    files = {}
    held = [
        "The sky opened and an unusual bird landed near the station.",
        "The gardener found a door under the orchard.",
    ]
    fresh = "A child discovers a country made of origami."
    for split, prompts in (("validation", held[:1]), ("test", held[1:]), ("train", [*held, fresh])):
        file = tmp_path / (split + ".parquet")
        pq.write_table(pa.table({"prompt": ["[ WP ] " + p for p in prompts]}), file)
        files[split] = file.name, file_sha256(file)
    monkeypatch.setattr(topic_briefs, "WP_FILES", files)
    [(premise, story)] = list(topic_briefs.stories(tmp_path))
    assert premise == fresh and training_source(story)
    assert not training_source({**story, "source_split": "validation"})
    path = tmp_path / "wiki.parquet"
    ids = list(map(str, range(16)))
    pq.write_table(
        pa.table(
            {
                "id": ids,
                "title": ids,
                "url": ["https://en.wikipedia.org/wiki/" + i for i in ids],
                "text": ["A small town on the coast grew around the region's first public harbor."] * len(ids),
            }
        ),
        path,
    )
    monkeypatch.setattr(topic_briefs, "WIKI_SHA", file_sha256(path))
    pages = [r for _, r in topic_briefs.articles(path)]
    assert len({r["source_id"] for r in pages}) == len(ids) == len(pages)
    assert {r["genre"] for r in pages} == {"article", "explanatory"}
    assert all(training_source(r) and not training_source({**r, "subset": "20231101.fr"}) for r in pages)


def test_validation_intake_uses_unique_preassigned_groups_and_leaves_test_splits_closed():
    from paper_collection import reserved_group, shard_folder  # noqa: PLC0415
    from paper_data import ULTRACHAT  # noqa: PLC0415
    from ultrachat_briefs import take_reserved  # noqa: PLC0415

    buckets = {g: [{"genre": g, "group_id": f"{g}/{i}"} for i in range(1600)] for g in GENRES}
    original = {r["group_id"] for rows in buckets.values() for r in rows}
    reserved = take_reserved(buckets)
    held = {r["group_id"] for r in reserved}
    remaining = {r["group_id"] for rows in buckets.values() for r in rows}
    assert len(held) == 256 and all(reserved_group(uid) for uid in held)
    assert held.isdisjoint(remaining) and held | remaining == original
    assert shard_folder(Path(), "mixed", 0, "reserved") == Path("paper/reserved/mixed/0")
    with pytest.raises(ValueError):
        shard_folder(Path(), "mixed", 1, "reserved")
    assert not training_source(
        {"dataset": "HuggingFaceH4/ultrachat_200k", "revision": ULTRACHAT, "source_split": "test_gen"}
    )


def test_supplemental_explanations_keep_the_prompt_screen():
    from ultrachat_briefs import question_genre  # noqa: PLC0415

    assert question_genre("Why does the sky turn red at sunset?") == "explanatory"
    for prompt in ("When does the sun set?", "How does Python work?", "Why is it?", "how do " + "clouds " * 359):
        assert question_genre(prompt) is None


def test_full_shards_keep_only_requests_for_the_assigned_form_and_preserve_the_sample(tmp_path):
    from paper_bulk import direct_shards  # noqa: PLC0415
    from records import file_sha256, read_jsonl, write_json, write_jsonl  # noqa: PLC0415
    from writing_requests import direct_request  # noqa: PLC0415

    for genre, prompt in (
        ("article", "Write a VBA script that finds each column in an article."),
        ("copy", "Write a C++ program that counts how many of each letter appears."),
        ("creative", "Create a mixed media piece which tells a story."),
        ("creative", "How do I craft a background story?"),
        ("article", "Write an outline for a magazine article."),
    ):
        assert not direct_request({"genre": genre, "prompt": prompt})
    folder = tmp_path / "paper/intake/copy"
    rows = [{"id": i, "genre": "copy", "prompt": f"Please draft a newsletter about {i}."} for i in range(515)]
    rows[257]["prompt"] = "Create a plan for writing a newsletter."
    file = folder / "inventory.jsonl"
    write_jsonl(file, rows)
    write_json(folder.parent / "inventory.json", {"inventory": {"copy": {"count": 515, "sha256": file_sha256(file)}}})
    write_jsonl(folder / "0/assignments.jsonl", rows[:256])
    assert list(direct_shards(tmp_path, "intake", "copy")) == [1, 2]
    packed = sum((read_jsonl(folder / f"direct-{i}/assignments.jsonl") for i in (1, 2)), [])
    assert packed == rows[256:257] + rows[258:]
    write_jsonl(folder / "direct-1/assignments.jsonl", rows[:1])
    with pytest.raises(ValueError, match="refusing to change"):
        list(direct_shards(tmp_path, "intake", "copy"))


def test_bulk_collection_requires_both_recovered_pilot_and_measured_supply(tmp_path):
    from paper_collection import bulk_ready  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415

    receipt = tmp_path / "pilot/dpo-paper/trained.json"
    calibration = tmp_path / "paper/calibration.json"
    write_json(calibration, {"sufficient_at_measured_yield": True})
    for history in ({}, {"steps": 4, "resumed_at": []}, {"steps": 2, "resumed_at": [2]}):
        write_json(receipt, history)
        with pytest.raises(ValueError, match="four-step"):
            bulk_ready(tmp_path)
    write_json(receipt, {"steps": 4, "resumed_at": [2]})
    bulk_ready(tmp_path)
    write_json(calibration, {"sufficient_at_measured_yield": False})
    with pytest.raises(ValueError, match="measured yields"):
        bulk_ready(tmp_path)


def test_bulk_only_collects_the_missing_genre_and_replaces_exact_screen_rejections(tmp_path, monkeypatch):
    import paper_bulk  # noqa: PLC0415
    from records import file_sha256, write_json, write_jsonl  # noqa: PLC0415

    def save(folder, rows):
        file = folder / "train-pairs.jsonl"
        write_jsonl(file, rows)
        write_json(folder / "selection.json", {"pairs_sha256": file_sha256(file)})

    def row(genre, index):
        prompts = {
            "creative": "Write a story.",
            "article": "Write an essay.",
            "copy": "Draft an email.",
            "explanatory": "Explain gravity.",
        }
        return {"genre": genre, "group_id": f"{genre}-{index}", "validation": index < 64, "prompt": prompts[genre]}

    monkeypatch.setattr(paper_bulk, "is_validation_group", lambda r: r["validation"])
    monkeypatch.setattr(paper_bulk, "reserved_group", lambda group: int(group.split("-")[1]) < 64)
    monkeypatch.setattr(paper_bulk, "direct_shards", lambda root, intake, genre: [1, 2] if genre == "copy" else [])
    write_json(tmp_path / "pilot/dpo-paper/trained.json", {"steps": 4, "resumed_at": [2]})
    save(tmp_path / "full/human-preferences/derived", [])
    intake = tmp_path / "paper/intake"
    stats = {
        g: {
            "accepted": 1,
            "assigned": 1,
            "upper_usd_per_pair": 0.1,
            "vllm_generation_seconds": 1,
            "wall_seconds": {"draw_seconds": 2},
            "cost_upper_usd": 0.1,
        }
        for g in GENRES
    }
    write_json(
        tmp_path / "paper/calibration.json",
        {"sufficient_at_measured_yield": True, "sources": {"intake": {"genres": stats}}},
    )
    for genre in GENRES:
        write_jsonl(intake / genre / "0/assignments.jsonl", [row(genre, 0)])
        save(intake / genre / "0", [row(genre, i) for i in range(1814 - int(genre == "copy"))])
    for shard in (1, 2):
        write_jsonl(intake / "copy" / f"direct-{shard}/assignments.jsonl", [row("copy", 1812 + shard)])
    collected, freezes = [], []

    def collect(cmd, check):
        genre = cmd[cmd.index("--genre") + 1]
        shard = cmd[-1]
        collected.append((genre, shard))
        save(intake / genre / ("direct-" + shard), [row(genre, 1812 + int(shard))])

    def freeze(stage, size, digest, **kwargs):
        assert (stage, size) == ("freeze", "full")
        freezes.append(digest)
        if len(freezes) == 1:
            return {
                "roles": {g: {"train": 1750 - int(g == "copy"), "validation": 64} for g in GENRES},
                "preferred_length": {g: {"longer": 1, "shorter": 1} for g in GENRES},
            }
        return {"hashes": {"train": "finished"}}

    monkeypatch.setattr(paper_bulk.subprocess, "run", collect)
    assert paper_bulk.build(tmp_path, freeze, False)["hashes"] == {"train": "finished"}
    assert collected == [("copy", "1"), ("copy", "2")] and len(set(freezes)) == 2


def test_supply_forecast_uses_both_frozen_roles_and_skips_completed_batches(tmp_path, monkeypatch):
    import paper_bulk  # noqa: PLC0415
    from records import write_jsonl  # noqa: PLC0415

    sample = {"genre": "article", "prompt": "Write an article.", "group_id": "reserved"}
    folder = tmp_path / "paper/intake/article"
    write_jsonl(folder / "0/assignments.jsonl", [sample, {**sample, "prompt": "Suggest topics."}])
    write_jsonl(folder / "direct-2/assignments.jsonl", [sample, {**sample, "group_id": "new-train"}])
    monkeypatch.setattr(paper_bulk, "reserved_group", lambda group: group == "reserved")
    stats = {
        "accepted": 1,
        "assigned": 2,
        "cost_upper_usd": 3,
        "vllm_generation_seconds": 360,
        "wall_seconds": {"draw_seconds": 720},
    }
    report = paper_bulk.forecast(
        tmp_path,
        "article",
        {"intake": {"genres": {"article": stats}}},
        [(1, 1, "intake"), (2, 2, "intake")],
        {"train": 1748, "validation": 100},
        {folder / "direct-1"},
    )
    assert (report["expected_train"], report["expected_validation"]) == (1749, 101)
    assert not report["reaches_both_at_sample_rate"]
    assert (report["additional_briefs"], report["additional_batches"], report["collection_planning_usd"]) == (2, 1, 3)
    assert report["writer_generation_hours"] == 0.1 and report["projected_stage_wall_hours"]["draw_seconds"] == 0.2
    assert report["inventory_yield"]["both_quotas_met"] == 0
    assert report["inventory_yield"]["remaining_groups"] == 2


def test_supply_uncertainty_uses_shared_source_yield_and_groups_beyond_projected_stop(tmp_path, monkeypatch):
    import paper_bulk  # noqa: PLC0415
    from records import write_jsonl  # noqa: PLC0415

    folder = tmp_path / "paper/intake/copy"
    train = {"genre": "copy", "prompt": "Write an email.", "group_id": "train"}
    held = {**train, "group_id": "held"}
    write_jsonl(folder / "0/assignments.jsonl", [train])
    write_jsonl(folder / "direct-1/assignments.jsonl", [train, held])
    write_jsonl(folder / "direct-2/assignments.jsonl", [{**train, "group_id": "extra"}])
    monkeypatch.setattr(paper_bulk, "reserved_group", lambda group: group == "held")
    stats = {"accepted": 1, "assigned": 1, "cost_upper_usd": 1, "vllm_generation_seconds": 1, "wall_seconds": {}}
    sources = {"intake": {"genres": {"copy": stats}}}
    queue = [(1, 1, "intake"), (2, 2, "intake")]
    observed = {"train": 1749, "validation": 63}
    first = paper_bulk.forecast(tmp_path, "copy", sources, queue[:1], observed, set())["inventory_yield"]
    # One future success in each split has probability E[p^2] under Beta(1.5, 0.5).
    assert abs(first["both_quotas_met"] / first["trials"] - 0.625) < 0.012
    report = paper_bulk.forecast(tmp_path, "copy", sources, queue, observed, set())
    assert report["additional_batches"] == 1 and report["inventory_yield"]["remaining_groups"] == 3
    assert report["inventory_yield"]["both_quotas_met"] > first["both_quotas_met"]


def test_dispatch_reuses_slots_only_when_inflight_assignments_cannot_fill_both_quotas(tmp_path, monkeypatch):
    from collections import Counter  # noqa: PLC0415

    import paper_bulk  # noqa: PLC0415
    from records import write_jsonl  # noqa: PLC0415

    monkeypatch.setattr(paper_bulk, "reserved_group", lambda group: group.endswith("held"))
    queue = {g: [] for g in GENRES}
    targets = {g: {"train": 0, "validation": 0} for g in GENRES}
    counts = {g: Counter() for g in GENRES}
    for genre in ("article", "copy"):
        targets[genre] = {"train": 3, "validation": 1}
        for shard in range(1, 6):
            queue[genre].append((shard, shard, "intake"))
            folder = paper_bulk.shard_folder(tmp_path, genre, shard)
            groups = [{"group_id": f"{genre}-{shard}-{role}"} for role in ("train", "train2", "held")]
            write_jsonl(folder / "assignments.jsonl", groups)
    jobs = dict(paper_bulk.next_jobs(tmp_path, queue, counts, targets, set(), {}))
    assert list(jobs) == [(g, "intake", s) for s in (1, 2) for g in ("article", "copy")]
    counts["article"].update(train=1, validation=1)
    counts["copy"].update(train=3, validation=1)
    active = {("article", "intake", 2): {"train": 2, "validation": 1}}
    done = {paper_bulk.shard_folder(tmp_path, "article", 1)}
    assert list(paper_bulk.next_jobs(tmp_path, queue, counts, targets, done, active)) == []


def test_full_collection_weights_sources_by_cost_after_prompt_filter(tmp_path, monkeypatch):
    import paper_bulk  # noqa: PLC0415
    from records import write_jsonl  # noqa: PLC0415

    sample = [{"genre": "article", "prompt": "Write an article about coffee."}]
    sources = {}
    for intake, prompts, cost in (
        ("intake", [*sample, {"genre": "article", "prompt": "Suggest topics."}], 2),
        ("grounded", sample, 4),
    ):
        write_jsonl(tmp_path / "paper" / intake / "article/0/assignments.jsonl", prompts)
        sources[intake] = {"genres": {"article": {"accepted": 1, "upper_usd_per_pair": cost}}}
    monkeypatch.setattr(paper_bulk, "direct_shards", lambda *args: range(1, 6))
    queue = paper_bulk.collection_queue(tmp_path, "article", sources)
    assert [intake for _, _, intake in queue[:3]] == ["intake"] * 3
    assert (4.0, 1, "grounded") in queue


def test_independent_genre_buckets_and_split_membership(tmp_path):
    class Tokenizer:
        eos_token_id = 1

        def apply_chat_template(self, dialog, **kwargs):
            return [42] * len(dialog[-1]["content"].split()) + [1]

    pairs = []
    for genre in GENRES:
        for i in range(150):
            # Alphabetic IDs stay distinct under the benchmark's numeric normalization.
            k = genre + chr(97 + i // 26) + chr(97 + i % 26)
            pairs.append(
                {
                    "id": k,
                    "group_id": k,
                    "prompt": "prompt " + k,
                    "chosen": "chosen " + k,
                    "rejected": "rejected " + k,
                    "genre": genre,
                    "source_split": "train",
                    "label_source": "blinded_open_critic",
                }
            )
    freeze(pairs, tmp_path, size="pilot", tokenizer=Tokenizer(), overlap=Overlap())
    train, validation = load_splits(tmp_path, "pilot")
    assert (len(train), len(validation)) == (16, 4)
    assert all(not is_validation_group(r) for r in train)
    assert all(is_validation_group(r) for r in validation)
    (tmp_path / "validation.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="split changed"):
        load_splits(tmp_path, "pilot")
    with pytest.raises(ValueError, match="insufficient"):
        freeze(pairs, tmp_path / "full", tokenizer=Tokenizer(), overlap=Overlap())
    assert not (tmp_path / "full/splits.json").exists()
    with pytest.raises(ValueError, match="insufficient"):
        freeze(pairs, tmp_path / "screened-pilot", size="screened-pilot", tokenizer=Tokenizer(), overlap=Overlap())
    forms = {
        "creative": "Write a story.",
        "article": "Write an article.",
        "copy": "Draft an email.",
        "explanatory": "Explain gravity.",
    }
    for i, p in enumerate(pairs):
        p["prompt"] = forms[p["genre"]] + " " + p["id"]
        p["chosen" if i % 2 else "rejected"] += " longer"
    from records import sha256_text  # noqa: PLC0415

    explanations = [r for r in pairs if r["genre"] == "explanatory" and not is_validation_group(r)]
    last = max(explanations, key=lambda r: sha256_text("split-17/" + r["group_id"]))
    for r in explanations:
        r["rejected" if r is last else "chosen"] += " some more words"
    screened = tmp_path / "screened-pilot"
    freeze(pairs, screened, size="screened-pilot", tokenizer=Tokenizer(), overlap=Overlap())
    t, v = load_splits(screened, "screened-pilot")
    assert (len(t), len(v)) == (64, 12)
    assert last["id"] in {r["id"] for r in t}
    assert all(not is_validation_group(r) for r in t) and all(is_validation_group(r) for r in v)


def test_scalars_merge_eval_and_never_contain_text():
    history = [
        {"step": 1, "loss": 0.69, "prompt": "private", "rewards/margins": 0.2},
        {"step": 1, "eval_loss": 0.68, "eval_rejected": "private"},
        {"step": 2, "grad_norm": float("inf"), "loss": 0.61},
    ]
    assert scalar_history(history) == [
        {"step": 1, "loss": 0.69, "rewards/margins": 0.2, "eval_loss": 0.68},
        {"step": 2, "loss": 0.61},
    ]


def test_wandb_rejects_non_private_or_missing_project():
    pytest.importorskip("wandb")
    for result in (None, {"access": "PUBLIC"}, {"access": "OPEN"}):
        client = SimpleNamespace(execute=lambda *args, v=result: {"project": v})
        with pytest.raises(ValueError, match="private visibility"):
            private_project(SimpleNamespace(client=client), "owner")
    private_project(
        SimpleNamespace(client=SimpleNamespace(execute=lambda *args: {"project": {"access": "PRIVATE"}})), "owner"
    )


def test_paper_recipe_and_each_genre(monkeypatch):
    recipe = Path(__file__).resolve().parents[2] / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
    monkeypatch.setattr(train_experiment, "RECIPE", recipe)
    conf = train_experiment.configuration("dpo-paper", False, "base", "paired-data", "out")
    assert (conf["save_steps"], conf["eval_steps"], conf["warmup_steps"]) == (50, 100, 27)
    assert conf["report_to"] == "none" and conf["generate_eval_examples"] is False
    assert conf["gradient_accumulation_steps"] == 8 and conf["beta"] == 0.1
    assert [
        genre_of(t)
        for t in (
            "Write a short story about a potter",
            "Write an article about coffee",
            "Draft a newsletter about bread",
            "Please explain how bread rises",
        )
    ] == list(GENRES)


def test_length_comparison_changes_only_the_surplus_token_weight(monkeypatch):
    recipe = Path(__file__).resolve().parents[2] / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
    monkeypatch.setattr(train_experiment, "RECIPE", recipe)
    original = {
        "config": train_experiment.configuration("dpo-paper", True, "vanilla", "pairs", "first"),
        "splits_sha256": "same-frozen-groups",
    }
    request = {
        **original,
        "config": train_experiment.configuration("dpo-paper-ld", True, "vanilla", "same-pairs", "second"),
    }
    train_experiment.verify_length_comparison(request, original)
    for changed in (
        {**request, "splits_sha256": "new-draw"},
        {**request, "config": {**request["config"], "beta": 0.2}},
        {**request, "config": {**request["config"], "ld_alpha": 1.0}},
    ):
        with pytest.raises(ValueError, match="original screened pilot"):
            train_experiment.verify_length_comparison(changed, original)


def test_monitored_length_pilot_keeps_separate_receipts_and_wandb_history(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    wandb = pytest.importorskip("wandb")
    import paper_control as ctl  # noqa: PLC0415

    calls = []
    relays = []

    def relay(argv):
        relays.append(argv)
        return SimpleNamespace(wait=lambda **kwargs: 0, poll=lambda: 0)

    def call(stage, *args, **kwargs):
        assert stage == "fit" and kwargs["pilot"]
        calls.append(args)
        return {"steps": 8}

    monkeypatch.setattr(ctl, "ROOT", tmp_path)
    monkeypatch.setenv("WANDB_ENTITY", "local-test")
    monkeypatch.setattr(wandb, "Api", lambda **kwargs: None)
    monkeypatch.setattr(paper_metrics, "private_project", lambda *args: None)
    monkeypatch.setattr(paper_metrics, "confirm_checkpoint", lambda state, group, *_: (state, group))
    monkeypatch.setattr(ctl.subprocess, "Popen", relay)
    monkeypatch.setattr(ctl.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(ctl, "call", call)
    size = "screened-pilot"
    for method, suffix in (("dpo-paper", ""), ("dpo-paper-ld", "-ld")):
        state, group = ctl.monitored_fit(size, False, method)["wandb_checkpoint"]
        assert group == f"inkling2-mini-paper-v1-{size}{suffix}" and group in relays[-1]
        assert state == tmp_path / size / method / "checkpoints/checkpoint-8/trainer_state.json"
    assert calls == [(size, 0), (size, 0, "dpo-paper-ld")]


@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("eventual", [b'{"attempt":1,"steps":[]}', b"{"])
def test_tracker_retries_partial_volume_reads_but_reports_persistent_corruption(monkeypatch, eventual, finished):
    pytest.importorskip("wandb")
    responses = iter([b"", bytes.fromhex("0000007b00"), eventual, eventual])
    delays = []

    def read(path):
        if finished and path.endswith("/trained.json"):
            return [b'{"steps":8}']
        if path.endswith("/metrics.json"):
            return [next(responses)]
        raise FileNotFoundError(path)

    monkeypatch.setattr(paper_metrics.time, "sleep", delays.append)
    args = {"remote": SimpleNamespace(read_file=read), "offline": True, "watch": finished}
    if eventual == b"{":
        with pytest.raises(json.JSONDecodeError):
            paper_metrics.sync(Path("pilot"), "test", **args)
        assert delays == [2, 2, 2]
    else:
        paper_metrics.sync(Path("pilot"), "test", **args)
        assert delays == [2, 2]


def test_tracker_survives_a_whole_partial_poll_and_rechecks_after_training(monkeypatch, caplog):
    pytest.importorskip("wandb")
    finished = iter([FileNotFoundError(), b'{"steps":8}'])
    metrics = iter([b"{"] * 4 + [b'{"attempt":1,"steps":[]}'])
    seen = []

    def read(path):
        seen.append(path)
        if path.endswith("/trained.json"):
            result = next(finished)
            if isinstance(result, Exception):
                raise result
            return [result]
        if path.endswith("/metrics.json"):
            return [next(metrics)]
        if path.endswith("/trainer_state.json"):
            return [b'{"log_history":[]}']
        raise FileNotFoundError(path)

    monkeypatch.setattr(paper_metrics.time, "sleep", lambda _: None)
    paper_metrics.sync(Path("full"), "test", remote=SimpleNamespace(read_file=read), offline=True, watch=True)
    assert seen.count("/training-v1/full/metrics.json") == 5
    assert seen[-1].endswith("checkpoint-8/trainer_state.json")
    assert "next poll" in caplog.text


def test_published_pilots_can_evaluate_independently_and_full_evaluations_share_a_lock(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import paper_control  # noqa: PLC0415
    import paper_evaluation  # noqa: PLC0415

    monkeypatch.setattr(paper_control, "ROOT", tmp_path)
    monkeypatch.setattr(paper_evaluation, "evaluate", lambda *args, **kwargs: {})
    monkeypatch.setenv("MODAL_PROFILE", "participant")
    for size in ("screened-pilot", "full"):
        for method in ("dpo-pedrotti", "dpo-published-mix"):
            argv = ["ctl", "evaluate", "--size", size, "--method", method, "--baseline", str(tmp_path)]
            monkeypatch.setattr(sys, "argv", argv)
            paper_control.main()
    locks = tmp_path / "paper/calls"
    assert len(list(locks.glob("evaluate-*-screened-pilot-*.lock"))) == 2
    assert len(list(locks.glob("evaluate-*-full*.lock"))) == 1


def test_tracker_can_backfill_after_transport_failure_without_duplicate_steps(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")

    histories = defaultdict(list)
    calls = []
    down = True

    class Run:
        url = "https://wandb.ai/test/private"

        def __init__(self, name):
            self.name = name
            self.step = max((v["step"] for v in histories[name]), default=-1) + 1

        def log(self, row, step):
            nonlocal down
            if down and step == 2:
                down = False
                raise ConnectionError("tracker offline")
            histories[self.name].append(row)

        def finish(self):
            pass

    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(viewer=SimpleNamespace(username="writer")))
    monkeypatch.setattr(paper_metrics, "private_project", lambda api, entity: calls.append(entity))
    monkeypatch.setattr(wandb, "init", lambda **kwargs: Run(kwargs["name"]))
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    history = [{"step": i, "loss": 1 / i, "prompt": "private"} for i in range(1, 5)]
    path = tmp_path / "trainer_state.json"
    path.write_text(json.dumps({"log_history": history}))
    with pytest.raises(ConnectionError):
        paper_metrics.sync(path, "x")
    paper_metrics.sync(path, "x")
    paper_metrics.sync(path, "x")
    assert calls == ["writer"] * 3
    assert histories["checkpoint"] == paper_metrics.scalar_history(history)


def test_hosted_sparse_validation_and_losses_are_verified_without_resuming_a_complete_run(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    history = [
        {"step": 1, "loss": 0.69, "tokens_per_second": 138.1},
        {"step": 2, "loss": 0.65},
        {"step": 2, "eval_loss": 0.61},
    ]
    path = tmp_path / "trainer_state.json"
    path.write_text(json.dumps({"log_history": history}))
    summary = {"step": 1, "loss": 0.69}

    def scan(min_step, max_step, page_size):
        assert min_step == 0 and max_step == 3
        return [dict(row, _step=row["step"]) for row in scalar_history(history)]

    run = SimpleNamespace(scan_history=scan, summary=summary, url="private-chart")
    delayed = SimpleNamespace(
        scan_history=lambda **kwargs: [
            {k: v for k, v in row.items() if k != "tokens_per_second"} for row in scan(**kwargs)
        ],
        summary={},
    )
    snapshots = iter([delayed, run])
    api = SimpleNamespace(current=delayed)
    api.run = lambda _: api.current
    api.flush = lambda: setattr(api, "current", next(snapshots))
    monkeypatch.setattr(paper_metrics.time, "sleep", lambda _: None)
    monkeypatch.setattr(paper_metrics, "sync", lambda *a: pytest.fail("the complete run was already synced"))
    assert paper_metrics.confirm_checkpoint(path, "pilot", api, "writer") == "private-chart"
    assert summary == {"step": 2, "loss": 0.65, "eval_loss": 0.61}


def test_partial_checkpoint_and_final_validation_callback(tmp_path):
    callback = recording_callback(tmp_path)
    state = SimpleNamespace(global_step=1, max_steps=4, is_world_process_zero=True, log_history=[])
    control = SimpleNamespace(should_save=False, should_training_stop=False, should_evaluate=False)
    callback.on_train_begin(None, state, control)
    state.log_history = [{"step": 1, "loss": 0.69, "num_attended_tokens_seen": 1000, "text": "private"}]
    callback.on_log(None, state, control)
    values = json.loads((tmp_path / "metrics.json").read_bytes())["steps"][0]
    assert values["tokens_per_second"] > 0 and "text" not in values
    callback.on_train_begin(None, state, control)
    state.log_history.append({"step": 2, "loss": 0.65, "num_attended_tokens_seen": 750})
    callback.on_log(None, state, control)
    assert state.log_history[-1]["tokens_per_second"] > 0
    callback.call_started -= 2401
    callback.on_step_end(None, state, control)
    assert control.should_save and control.should_training_stop and not control.should_evaluate
    state.global_step = 4
    callback.on_step_end(None, state, control)
    assert control.should_evaluate


def test_serving_shard_lookup_needs_only_standard_library():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from pathlib import Path; from paper_collection import shard_folder; "
            "assert shard_folder(Path(), 'copy', 2, 'marketing') == Path('paper/marketing/copy/direct-2')",
        ],
        cwd=Path(__file__).parent,
        check=True,
    )


def test_detector_screen_checkpoints_in_chunks_and_rejects_reversed_draws(tmp_path, monkeypatch):
    import policy_data  # noqa: PLC0415
    import training_mage  # noqa: PLC0415
    from generate import assignment_seed  # noqa: PLC0415
    from paper_collection import REVISION, screen  # noqa: PLC0415
    from records import file_sha256, sha256_text, write_json, write_jsonl  # noqa: PLC0415

    prompts = [{"id": str(i), "prompt": str(i)} for i in range(33)]
    draws = [
        {
            "id": r["id"],
            "writer_revision": REVISION,
            "prompt_sha256": sha256_text(r["prompt"]),
            "answers": [
                {
                    "text": "draft",
                    "text_sha256": sha256_text("draft"),
                    "seed": s,
                    "item_seed": assignment_seed(s, r["id"]),
                }
                for s in (17, 29)
            ],
        }
        for r in prompts
    ]
    monkeypatch.setattr(training_mage, "training_scorer", lambda journal: (None, {}))
    monkeypatch.setattr(policy_data, "label", lambda *args: None)
    receipts = []

    def save():
        write_jsonl(tmp_path / "draws.jsonl", draws)
        write_jsonl(tmp_path / "assignments.jsonl", prompts)
        write_json(
            tmp_path / "draws-receipt.json",
            {
                "count": len(draws),
                "settings": {"revision": REVISION, "seeds": [17, 29]},
                **{name + "_sha256": file_sha256(tmp_path / (name + ".jsonl")) for name in ("draws", "assignments")},
            },
        )

    save()
    assert screen(tmp_path, lambda: receipts.append(1))["assigned"] == 33 and len(receipts) == 2
    draws[0]["answers"].reverse()
    save()
    with pytest.raises(ValueError, match="draft provenance"):
        screen(tmp_path, lambda: None)


def test_paid_retry_requires_a_terminal_call_and_preserves_its_reservation(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import paper_control as ctl  # noqa: PLC0415

    monkeypatch.setattr(ctl, "ROOT", tmp_path)
    calls = tmp_path / "paper/calls"
    calls.mkdir(parents=True)
    (tmp_path / "compute.json").write_text("[]")
    key = ctl.json_digest([ctl.APP, "draw", "copy"])
    path = calls / (key + ".json")
    old = {"state": "running", "pilot": True, "reserved_usd": 4.5, "call_id": "fc-old", "started": 1}
    path.write_text(json.dumps(old))

    def finished(timeout):
        assert timeout == 0
        raise ctl.modal.exception.RemoteError("worker failed")

    job = SimpleNamespace(
        object_id="fc-old",
        get=finished,
        get_call_graph=lambda: [SimpleNamespace(status=SimpleNamespace(name="FAILURE"))],
    )
    monkeypatch.setattr(ctl.modal.FunctionCall, "from_id", lambda *a: job)
    monkeypatch.setenv("HALO_PAPER_PILOT_USD", "5")
    with pytest.raises(ValueError, match="used/reserved 4.50"):
        ctl.call("draw", "copy", timeout=2400, rate=6, pilot=True, retry=True)
    assert json.loads((calls / f"{key}.fc-old.json").read_bytes())["terminal_status"] == "FAILURE"
    assert not path.exists()
    monkeypatch.setenv("HALO_PAPER_PILOT_USD", "100")
    new = SimpleNamespace(object_id="fc-new", get=lambda: {"count": 256})
    monkeypatch.setattr(ctl.modal.Function, "from_name", lambda *a, **k: SimpleNamespace(spawn=lambda *a: new))
    assert ctl.call("draw", "copy", timeout=2400, rate=6, pilot=True, retry=True) == {"count": 256}
    assert ctl.call("draw", "copy", timeout=2400, rate=6, pilot=True) == {"count": 256}
    path.write_text(json.dumps(old))

    def still_running(timeout=None):
        if timeout == 0:
            raise TimeoutError
        return {"count": 256}

    job.get = still_running
    assert ctl.call("draw", "copy", timeout=2400, rate=6, pilot=True, retry=True) == {"count": 256}
    assert json.loads(path.read_bytes())["call_id"] == "fc-old"


def test_concurrent_volume_creation_accepts_only_identical_content(tmp_path):
    modal = pytest.importorskip("modal")
    from contextlib import contextmanager  # noqa: PLC0415

    from paper_control import upload  # noqa: PLC0415

    file = tmp_path / "manifest"
    file.write_bytes(b"frozen")

    class Volume:
        published = None

        def read_file(self, path):
            if self.published is None:
                raise FileNotFoundError
            return [self.published]

        @contextmanager
        def batch_upload(self):
            yield SimpleNamespace(put_file=lambda *_: None)
            self.published = self.other
            raise modal.exception.InvalidError("path already exists")

    volume = Volume()
    volume.other = b"frozen"
    upload(volume, file, Path("manifest"))
    volume.published, volume.other = None, b"different"
    with pytest.raises(ValueError, match="different private data"):
        upload(volume, file, Path("manifest"))


@pytest.mark.parametrize(
    ("size", "candidate", "steps", "passes"),
    [
        ("full", "dpo-paper", 875, False),
        ("screened-pilot", "dpo-paper", 8, True),
        ("screened-pilot", "dpo-paper-ld", 8, True),
        ("screened-pilot", "dpo-published-mix", 8, True),
        ("screened-pilot", "dpo-published-edits", 8, True),
    ],
)
def test_development_gate_keeps_final_suites_sealed_on_failure_or_pilot(
    tmp_path, monkeypatch, size, candidate, steps, passes
):
    pytest.importorskip("modal")
    import paper_evaluation as ev  # noqa: PLC0415

    folder = tmp_path / size / candidate
    (folder / "development-17-scored").mkdir(parents=True)
    (folder / "trained.json").write_text(json.dumps({"steps": steps}))
    report = folder / "development-17-scored/report.json"
    report.write_text("{}")
    base = tmp_path / "base/vllm-development-scored"
    base.mkdir(parents=True)
    (base / "complete.json").write_text("{}")
    (folder / "comparison").mkdir()
    (folder / "comparison/comparison.json").write_text(json.dumps({"observed_development_gate": passes}))
    commands = []
    monkeypatch.setattr(ev.subprocess, "run", lambda argv, **kwargs: commands.append(argv))
    calls = []

    def call(stage, *args, **kwargs):
        assert kwargs["pilot"] == (size == "screened-pilot")
        calls.append((stage, args))
        return {"report_sha256": ev.file_sha256(report)}

    if candidate == "dpo-paper-ld":
        with pytest.raises(ValueError, match="scored original"):
            ev.evaluate(tmp_path, tmp_path / "base", tmp_path, call, size=size, candidate=candidate)
        assert not calls
        ev.write_json(folder.parent / "dpo-paper/development-17-scored/complete.json", {})
    result = ev.evaluate(tmp_path, tmp_path / "base", tmp_path, call, size=size, candidate=candidate)
    assert result["development_passed"] == passes
    if candidate == "dpo-paper-ld":
        assert result["original_dpo_comparison"] == str(folder / "comparison-to-dpo/comparison.md")
    assert [stage for stage, _ in calls] == ["export", "generate", "grade"]
    assert calls[-1][1] == (size, candidate, "development", "17")
    references = [args[args.index("--base") + 1] for args in commands if "--base" in args]
    assert references == [base] + (
        [folder.parent / "dpo-paper/development-17-scored"] if candidate == "dpo-paper-ld" else []
    )


def test_qualified_full_writer_scores_six_holdouts_and_calibrates_once(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import evaluate  # noqa: PLC0415
    import paper_evaluation as ev  # noqa: PLC0415

    sdk = MagicMock()
    sdk.App.return_value.function.side_effect = lambda **_: lambda f: SimpleNamespace(local=f)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    spec = importlib.util.spec_from_file_location("offline_modal_train", Path(ev.HERE) / "modal_train.py")
    modal_train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modal_train)

    folder = tmp_path / "full/dpo-paper"
    ev.write_json(folder / "trained.json", {"steps": 875, "adapter_sha256": "weights"})
    ev.write_json(tmp_path / "base/vllm-development-scored/complete.json", {})
    monkeypatch.setattr(modal_train, "stage_path", lambda size, method: tmp_path / size / method)
    monkeypatch.setattr(modal_train, "results", SimpleNamespace(commit=lambda: None, reload=lambda: None))
    holdout = []

    def fake_grader(argv, **kwargs):
        out = Path(argv[argv.index("--out") + 1])
        ev.write_json(out / "report.json", {})
        if argv[argv.index("--suite") + 1] == "holdout":
            holdout.append(argv)
            return
        comparison = {
            "observed_development_gate": True,
            "inputs": {"candidate": {"17": {"report_sha256": ev.file_sha256(out / "report.json")}}},
            "writers": {"candidate": {"adapter": {"adapter_model.safetensors": "weights"}}},
            "development": {
                "all": {"complete_unflagged": {"candidate_minus_base": 0.1}},
                "tellmeastory": {"quality": {"candidate_minus_base": 0.1}},
            },
        }
        ev.write_json(folder / "comparison/comparison.json", comparison)

    monkeypatch.setattr(evaluate, "main", fake_grader)

    def call(stage, *args, timeout, **kwargs):
        if len(args) >= 3 and args[2] == "holdout":
            assert (tmp_path / "full/finalist.json").is_file()
            assert timeout == {"generate": 7200, "grade": 28800}[stage]
        else:
            assert timeout == {"export": 1800, "generate": 2400, "grade": 3600}[stage]
        if stage == "grade":
            return modal_train.grade.local(*args)

    def process(argv, **kwargs):
        if ev.HERE / "compare.py" in argv:
            raise StopIteration("all six holdouts downloaded")

    monkeypatch.setattr(ev.subprocess, "run", process)
    with pytest.raises(StopIteration, match="all six holdouts downloaded"):
        ev.evaluate(tmp_path, tmp_path / "base", tmp_path, call)
    assert len(holdout) == 6 and all("--english-only" in argv for argv in holdout)
    assert [(Path(argv[argv.index("--out") + 1]).parent.name, argv[argv.index("--seed") + 1]) for argv in holdout] == [
        (method, seed) for seed in ("17", "29", "43") for method in ("vanilla", "dpo-paper")
    ]
    assert "--calibrate" in holdout[0] and "--controls-from" not in holdout[0]
    anchor = str(tmp_path / "full/vanilla/holdout-17-scored")
    for argv in holdout[1:]:
        assert "--calibrate" not in argv and argv[argv.index("--controls-from") + 1] == anchor


def test_holdout_threshold_equality_and_missing_scores_limit_the_claim(tmp_path):
    pytest.importorskip("modal")
    from paper_evaluation import final_report  # noqa: PLC0415

    metric = {"base": 0.4, "candidate": 0.41, "candidate_minus_base": 0.01, "paired_group_bootstrap95": [0, 0.03]}
    panel = {
        "assigned_groups": 555,
        "detector_eligible_english_groups": 555,
        "joint_unflagged_native_all_assigned": metric,
        "joint_unflagged_native_paired_full": metric,
        "joint_unflagged_calibrated_all_assigned": None,
        "paired_rubric_mean_out_of_10": {**metric, "paired_group_bootstrap95": [-0.49, 0.3]},
        "rubric_worst_case_on_all_assigned": {**metric, "paired_group_bootstrap95": [-0.5, 0.1]},
    }
    comparison = {"seeds": [17, 29, 43], "datasets": {"writingbench": panel, "beemo": {"assigned_groups": 200}}}
    ifeval = {"strict_prompt_accuracy": 0.8}
    outcome = final_report(tmp_path, comparison, ifeval, ifeval)
    assert not outcome["detector_gain_all_assigned"] and outcome["paired_quality_preserved"]
    assert not outcome["quality_preserved_in_missing_rating_sensitivity"]
    assert "Unavailable" in (tmp_path / "holdout.md").read_text()
