import io
import json
import tarfile

import final_panel
import pytest
import transfer_holdout
from records import file_sha256, sha256_text, write_json, write_jsonl
from shade_final import SEEDS, aggregate, clusters, compare, ifeval_paired


def _row(group, seed, passed, quality):
    return {
        "group_id": group,
        "seed": seed,
        "0.05": passed,
        "0.01": 0,
        "complete": 1,
        "covered": 1,
        "scorable_pass": passed,
        "quality": quality,
        "collapsed": 0,
        "words": 500,
    }


def test_premise_clusters_keep_their_three_seeds_and_pair_by_seed():
    base = [_row(g, s, 0, 6) for g in ("g1", "g2") for s in SEEDS]
    candidate = [_row(g, s, int(g == "g1"), 7 if s == 17 else None) for g in ("g2", "g1") for s in reversed(SEEDS)]
    pairs = clusters(base, candidate)
    assert [[(x["group_id"], x["seed"], y["seed"]) for x, y in seeds] for seeds in pairs] == [
        [("g1", s, s) for s in SEEDS],
        [("g2", s, s) for s in SEEDS],
    ]
    result = compare(base, candidate)
    assert result["0.05"]["candidate_minus_base"] == pytest.approx(0.5)
    assert result["0.05"]["source_groups"] == 2 and result["0.05"]["assigned_per_arm"] == 6
    assert result["quality"]["paired_observed"] == 2 and result["quality"]["candidate_minus_base"] == pytest.approx(1)
    # The pessimistic bound fills a missing candidate grade with 1: each premise averages (7 + 1 + 1) / 3 against 6.
    assert result["worst_case_quality"]["candidate_minus_base"] == pytest.approx(3 - 6)


def _scored_out(root, name, seed, rows, *, adapter=None, settings=None):
    out = root / f"{name}-{seed}"
    detectors = {d: {"flag": False, "status": "ok"} for d in ("conpara", "binoculars")}
    write_jsonl(out / "rows.jsonl", [{**row, "detectors": detectors} for row in rows])
    summary = {"seed": seed, "adapter": adapter, "settings": settings or {"max_new_tokens": 4096}}
    write_json(out / "summary.json", {**summary, "rows_sha256": file_sha256(out / "rows.jsonl")})
    return out


def test_aggregate_pairs_score_writer_folders_by_premise_and_seed(tmp_path):
    base_quality = {("g1", 17): None, ("g1", 29): 5, ("g2", 17): 6, ("g2", 29): 6}
    candidate_quality = {("g1", 17): 9, ("g1", 29): 7, ("g2", 17): 8, ("g2", 29): 6}
    base, candidate = [], []
    for seed in (29, 17):
        base.append(
            _scored_out(tmp_path, "base", seed, [_row(g, seed, 0, base_quality[g, seed]) for g in ("g1", "g2")])
        )
        candidate.append(
            _scored_out(
                tmp_path,
                "candidate",
                seed,
                [_row(g, seed, int(g == "g1" or seed == 17), candidate_quality[g, seed]) for g in ("g2", "g1")],
                adapter={"adapter_model.safetensors": "trained"},
            )
        )
    result = aggregate(base, candidate[::-1])
    assert result["seeds"] == [17, 29]
    assert result["adapters"] == {"base": None, "candidate": {"adapter_model.safetensors": "trained"}}
    assert (result["counts"]["base"]["0.05"], result["counts"]["candidate"]["0.05"]) == (0, 3)
    passed = result["comparison"]["0.05"]
    assert (passed["base"], passed["candidate"]) == (0, pytest.approx(0.75))
    assert passed["source_groups"] == 2 and passed["paired_group_bootstrap95"] is not None
    quality = result["comparison"]["quality"]
    assert quality["paired_observed"] == 3
    assert (quality["base"], quality["candidate"]) == (pytest.approx(5.5), pytest.approx(7))


def test_aggregate_refuses_edited_rows_a_missing_seed_and_other_settings(tmp_path):
    rows = {seed: [_row("g1", seed, 1, 6), _row("g2", seed, 0, 6)] for seed in (17, 29)}
    base = [_scored_out(tmp_path, "base", seed, rows[seed]) for seed in (17, 29)]
    candidate = [_scored_out(tmp_path, "candidate", seed, rows[seed]) for seed in (17, 29)]
    with pytest.raises(ValueError, match="different premises or seeds"):
        aggregate(base, candidate[:1])
    with pytest.raises(ValueError, match="repeated seed"):
        aggregate(base, [candidate[0], candidate[0]])
    other = _scored_out(tmp_path, "other", 29, rows[29], settings={"max_new_tokens": 2048})
    with pytest.raises(ValueError, match="different weights or generation settings"):
        aggregate(base, [candidate[0], other])
    with pytest.raises(ValueError, match="different generation settings"):
        aggregate(base, [_scored_out(tmp_path, "short", s, rows[s], settings={"max_new_tokens": 2048}) for s in rows])
    write_jsonl(candidate[1] / "rows.jsonl", rows[17])
    with pytest.raises(ValueError, match="differs from its summary"):
        aggregate(base, candidate)


def test_clusters_refuse_a_missing_seed():
    base = [_row("g1", s, 0, 6) for s in SEEDS]
    with pytest.raises(ValueError, match="different premises or seeds"):
        clusters(base, base[:2])


def test_ifeval_pairs_prompts_and_counts_gains_and_losses():
    keys = [f"p{i}" for i in range(541)]
    base = {"rows": [{"id": k, "strict_pass": i % 2 == 0, "loose_pass": True} for i, k in enumerate(keys)]}
    candidate = {
        "rows": [{"id": k, "strict_pass": i % 2 == 0 or i == 1, "loose_pass": i != 0} for i, k in enumerate(keys)]
    }
    result = ifeval_paired(base, candidate)
    assert (result["strict_pass"]["gained"], result["strict_pass"]["lost"]) == (1, 0)
    assert (result["loose_pass"]["gained"], result["loose_pass"]["lost"]) == (0, 1)
    assert result["strict_pass"]["delta_pp"] == pytest.approx(100 / 541)


def test_final_panel_rebuilds_from_the_archive_and_refuses_another_panel(tmp_path, monkeypatch):
    sources = [
        "[ WP ] A lighthouse keeper hears a knock.",
        "A dragon audits taxes.",
        "[ WP ] A lighthouse keeper hears a knock.",
    ]
    targets = ["Story one.", "Story two.", "Story three."]
    archive = tmp_path / "writingPrompts.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, lines in (("test.wp_source", sources), ("test.wp_target", targets)):
            data = "\n".join(lines).encode()
            info = tarfile.TarInfo("writingPrompts/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    digest = file_sha256(archive)
    for module in (transfer_holdout, final_panel):
        monkeypatch.setattr(module, "ARCHIVE", digest)
    keeper = sha256_text(" ".join(transfer_holdout.words(sources[0])))
    expected = tmp_path / "expected.jsonl"

    prompts, _, groups = transfer_holdout.test_groups(archive)
    write_jsonl(expected, transfer_holdout.panel_rows(prompts, groups, [keeper]))
    monkeypatch.setattr(final_panel, "FINAL_PANEL_SHA256", file_sha256(expected))
    record = {
        "archive_sha256": digest,
        "panel_sha256": file_sha256(expected),
        "manifest": {"groups": 1},
        "groups": [keeper],
    }
    (tmp_path / "final-panel.json").write_text(json.dumps(record))
    monkeypatch.setattr(final_panel, "GROUPS", tmp_path / "final-panel.json")
    built = final_panel.build(tmp_path / "data", archive)
    row = json.loads(built.read_text())
    assert row["source_rows"] == [0, 2] and row["prompt"].endswith("\n\nA lighthouse keeper hears a knock.")
    record["groups"] = [sha256_text(" ".join(transfer_holdout.words(sources[1])))]
    (tmp_path / "final-panel.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="differs from the sealed one"):
        final_panel.build(tmp_path / "other", archive)
