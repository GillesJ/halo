import re
from pathlib import Path

import writeup


def test_table_and_chart_quote_the_registered_panel_counts():
    page, chart = writeup.page(), writeup.chart_svg()
    for writer, counts in writeup.judged_counts().items():
        row = f"| {writeup.LABELS[writer]} | {counts['0.05']} of {counts['assigned']} "
        assert row in page
        assert f"{writeup.LABELS[writer]}: {counts['0.05']} of {counts['assigned']}" in chart
    assert "718 of 900" in page and "870 of 900" in page


def test_stage_one_gain_is_the_registered_paired_interval():
    low, high = writeup.FINAL["step-875-minus-vanilla"]["0.05"]["paired_group_bootstrap95"]
    assert "+13.8 to +19.9" in writeup.page() and round(100 * low, 1) == 13.8 and round(100 * high, 1) == 19.9


def test_validation_counts_add_up_per_register():
    for side in ("parent", "policy"):
        found = writeup.VALIDATION[side]
        assert sum(r["passes_calibrated"] for r in found["registers"].values()) == found["passes_calibrated"]


def test_page_without_chart_drops_only_the_image_line():
    full, bare = writeup.page(), writeup.page(chart=False)
    assert writeup.CHART in full and writeup.CHART not in bare
    assert full.replace(f"![Share of answers passing both detectors]({writeup.CHART})\n\n", "") == bare


def test_every_reference_cited_in_the_text_is_listed():
    page = writeup.page()
    cited = set(re.findall(r"\(([A-Z][a-z]+(?: et al\.)?(?: and [A-Z][a-z]+)?), \d{4}", page))
    listed = {who.rsplit(",", 1)[0] for who, _, _ in writeup.REFERENCES}
    assert cited <= listed, cited - listed


def test_stage_two_row_and_comparison_come_from_its_own_panel_score():
    page, own = writeup.page(), writeup.SCORED["counts"]["run-a"]
    assert f"| {writeup.LABELS['run-a']} | {own['0.05']} of {own['assigned']} " in page
    found = writeup.SCORED["comparisons"]["run-a-minus-step-875"]["0.05"]
    low, high = sorted(100 * abs(x) for x in found["paired_group_bootstrap95"])
    assert (
        f"by {100 * abs(found['candidate_minus_base']):.1f} points against stage 1 (95% interval {low:.1f} to {high:.1f})"
        in page
    )
    assert f"{writeup.SCORED['ifeval']['overall']['strict_passed']} after stage 2" in page


def test_intro_opens_with_a_two_sentence_business_case_ending_on_the_writer_then_names_the_judged_checkpoint():
    first, second = writeup.intro().split("\n\n")[:2]
    assert len(re.findall(r"[.!?](?:\s|$)", first)) == 2 and first.rstrip().endswith(
        f"so {writeup.NAME} is trained to write the way people do."
    )
    assert writeup.REPOS["step-875"] in second and "judged checkpoint" in second


def test_every_file_the_writeup_reads_ships_with_the_pages_that_import_it():
    read = set(re.findall(r'HERE / "([^"]+)"', Path(writeup.__file__).read_text()))
    assert read and read <= set(writeup.INPUTS), read - set(writeup.INPUTS)
