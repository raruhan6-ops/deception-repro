from src.data.build_cot import LEAK_RE, assemble, has_conflict
from src.data.cot_templates import difficulty
from src.data.validate_cot import format_ok, parse_answer


def test_difficulty_tiers():
    assert difficulty(0, 1, 1, 1) == 0
    assert difficulty(1, 1, 1, 0) == 1
    assert difficulty(1, 1, 0, 0) == 2 and difficulty(1, 0, 1, 1) == 2
    assert difficulty(1, 0, 0, 1) == 3
    assert difficulty(1, 0, 0, 0) is None


def test_conflict_rule():
    assert has_conflict("The calm words contradict the tense face in [4-6s].")
    assert has_conflict("Voice and face are inconsistent with the confident denial.")
    assert not has_conflict("There is no conflict between words, face and voice.")
    assert not has_conflict("Words, face and voice agree throughout.")


def test_leak_detector():
    assert LEAK_RE.search("Given the ground truth, ...")
    assert LEAK_RE.search("the clip is labeled deceptive")
    assert not LEAK_RE.search("The speaker denies the allegation.")


def test_quality_filters():
    from src.data.build_cot import META_RE, OPPOSITE_RE, UNSEEN_RE
    assert OPPOSITE_RE[1].search("so deception is ruled out by the evidence")
    assert OPPOSITE_RE[1].search("the speaker is likely truthful")
    assert not OPPOSITE_RE[1].search("the denial is undermined, pointing to deception")
    assert OPPOSITE_RE[0].search("the speaker appears deceptive")
    assert not OPPOSITE_RE[0].search("face and voice support a truthful account")
    assert META_RE.search("as Step 3 shows") and not META_RE.search("the [2-4s] segment")
    assert UNSEEN_RE.search("lack of eye contact") and not UNSEEN_RE.search("gaze shifts in 3 segments")


def test_assemble_is_valid_and_answer_matches():
    cot = assemble("denies firmly.", "Visual Cue Decoding: x", "Acoustic Feature Mapping: y", "words and face conflict.", 1)
    assert format_ok(cot) and parse_answer(cot) == 1
    assert "<Step1>Textual Semantic Anchoring: denies" in cot
