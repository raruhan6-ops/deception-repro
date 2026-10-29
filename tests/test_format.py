from src.data.validate_cot import format_ok, parse_answer, parse_answer_lenient, validate

GOOD = """<Think>
<Step1>Textual Semantic Anchoring: denies firmly.</Step1>
<Step2>Visual Cue Decoding: [4-6s] contempt 0.42, high AU au_6 0.94.</Step2>
<Step3>Acoustic Feature Mapping: [4-6s] F0 185 Hz, pauses 1.</Step3>
<Step4>Cross-Modal Conflict Reflection: calm words, tense face.</Step4>
</Think>
<Answer>Deceptive</Answer>"""


def test_good_format():
    assert format_ok(GOOD)
    assert parse_answer(GOOD) == 1


def test_missing_step_fails():
    assert not format_ok(GOOD.replace("<Step3>", "").replace("</Step3>", ""))


def test_out_of_order_fails():
    swapped = GOOD.replace("<Step1>", "<StepX>").replace("</Step1>", "</StepX>")
    assert not format_ok(swapped)


def test_text_after_answer_fails():
    assert not format_ok(GOOD + "\nI hope this helps.")


def test_unparseable_is_none_not_a_label():
    assert parse_answer("The person seems nervous.") is None
    assert parse_answer("<Answer>Maybe</Answer>") is None


def test_last_answer_wins_and_case_insensitive():
    assert parse_answer("<Answer>Deceptive</Answer> ... <answer> truthful </answer>") == 0


def test_lenient_separate_from_strict():
    t = "Final answer: Deceptive"
    assert parse_answer(t) is None
    assert parse_answer_lenient(t) == 1


def test_validate_grounding_and_timestamps():
    cues = "[4-6s] face: contempt 0.42; high AU: au_6 0.94"
    v = validate(GOOD, label=1, duration_s=17.0, cue_text=cues)
    assert v["format_ok"] and v["answer_matches_label"] and v["timestamps_ok"]
    assert v["numbers_grounded_frac"] == 1.0
    bad = GOOD.replace("0.42", "0.77")
    assert validate(bad, cue_text=cues)["numbers_grounded_frac"] == 0.5
    assert validate(GOOD.replace("[4-6s]", "[40-60s]"), duration_s=17.0)["timestamps_ok"] is False
