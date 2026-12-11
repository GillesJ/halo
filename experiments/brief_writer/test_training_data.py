from training_data import Overlap, eligible


def test_protects_eval_and_previous_training_groups():
    overlap = Overlap()
    sentence = "The reporter left town at 9 and took a train to the quiet village by the sea"
    overlap.check(sentence, insert=True)
    assert overlap.check(sentence.upper().replace("9", "7"))
    assert overlap.check(sentence + " nearby")
    assert not overlap.check("The reporter traveled to an entirely different destination by rail")


def test_requires_reviewed_human_source_metadata():
    valid = {"lang": "en", "review_result": True, "synthetic": False, "deleted": False}
    assert eligible(valid)
    for field in ("synthetic", "deleted", "review_result"):
        assert not eligible({**valid, field: not valid[field]})
