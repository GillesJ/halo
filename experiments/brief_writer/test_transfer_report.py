from transfer_report import paired, story_target


def test_missing_document_counts_as_unconfirmed_and_stays_out_of_paired_coverage():
    assert story_target("In third person, write between 1,200 and 1,400 words.") == 1200
    assert story_target("Set it in 1962. The word count should be around 900.") == 900
    rows = [
        {"group_id": str(i), "0.05": 1, "0.01": 1, "quality": 8, "complete": 1, "covered": 1, "scorable_pass": 1}
        for i in range(2)
    ]
    missing = {**rows[1], "0.05": 0, "0.01": 0, "quality": None, "covered": 0, "scorable_pass": None}
    result = paired(rows, [rows[0], missing])
    assert result["0.05"]["candidate"] == 0.5
    assert result["scorable_pass"]["paired_observed"] == 1
    assert result["quality"]["paired_observed"] == 1
    assert result["worst_case_quality"]["groups_in_estimate"] == 2
