from src.agent.fusion import fuse, text_ai_evidence


def test_no_signal_is_uncertain_with_zero_confidence():
    out = fuse(None, None)
    assert out["verdict"] == "uncertain" and out["confidence"] == 0.0


def test_image_only_high_is_ai_but_confidence_is_capped():
    out = fuse(0.99, None)
    assert out["verdict"] == "likely_ai" and out["confidence"] <= 0.8


def test_image_only_low_is_uncertain_because_the_detector_misses_unseen_generators():
    out = fuse(0.02, None)
    assert out["verdict"] == "uncertain" and out["confidence"] <= 0.3
    assert any("misses" in n for n in out["notes"])


def test_image_only_middle_is_uncertain():
    assert fuse(0.5, None)["verdict"] == "uncertain"


def test_text_alone_never_gives_a_verdict():
    out = fuse(None, 0.8)
    assert out["verdict"] == "uncertain" and out["confidence"] <= 0.3


def test_agreeing_signals_give_verdict():
    assert fuse(0.95, 0.8)["verdict"] == "likely_ai"
    assert fuse(0.05, 0.2)["verdict"] == "likely_human"


def test_strong_disagreement_is_uncertain_and_low_confidence():
    out = fuse(0.95, 0.2)
    assert out["verdict"] == "uncertain" and out["confidence"] <= 0.3
    assert any("disagree" in n for n in out["notes"])


def test_text_evidence_needs_enough_sentences_and_is_bounded():
    assert text_ai_evidence(0.1, 3) is None
    assert text_ai_evidence(0.0, 10) == 0.8
    assert text_ai_evidence(5.0, 10) == 0.2
    assert text_ai_evidence(0.3, 10) > text_ai_evidence(0.6, 10) > text_ai_evidence(0.8, 10)
