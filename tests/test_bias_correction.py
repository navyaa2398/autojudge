"""tests/test_bias_correction.py"""
import pytest
from autojudge.bias_correction import BiasCorrector


def test_verbosity_no_penalty_short_response():
    corrector = BiasCorrector()
    score, detected = corrector.correct_verbosity(4.5, "Short answer.", baseline_length=200)
    assert score == pytest.approx(4.5, abs=0.01)
    assert not detected


def test_verbosity_penalty_long_response():
    corrector = BiasCorrector()
    long_response = " ".join(["word"] * 500)
    score, detected = corrector.correct_verbosity(4.5, long_response, baseline_length=200)
    assert score < 4.5
    assert detected


def test_self_preference_no_offset():
    corrector = BiasCorrector(calibration_offsets={})
    score, applied = corrector.correct_self_preference(4.0, "fluency")
    assert score == 4.0
    assert not applied


def test_self_preference_with_offset():
    corrector = BiasCorrector(calibration_offsets={"fluency": 0.3})
    score, applied = corrector.correct_self_preference(4.0, "fluency")
    assert score == pytest.approx(3.7, abs=0.01)
    assert applied


def test_score_clamps_to_min():
    corrector = BiasCorrector(calibration_offsets={"safety": 5.0})
    score, _ = corrector.correct_self_preference(1.5, "safety")
    assert score == 1.0


def test_full_correction_returns_report():
    corrector = BiasCorrector(
        method="all",
        calibration_offsets={"factuality": 0.2}
    )
    long_response = " ".join(["word"] * 400)
    report = corrector.full_correction(4.5, long_response, "factuality")
    assert report.raw_score == 4.5
    assert report.corrected_score < 4.5
    assert len(report.corrections_applied) >= 1
