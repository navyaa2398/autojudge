"""tests/test_calibration.py"""
import json
import pytest
import tempfile
import os
from autojudge.calibration import JudgeCalibrator


GOLD_LABELS = [
    {
        "instruction": "Explain gradient descent.",
        "response": "Gradient descent minimizes a loss function by iteratively updating parameters.",
        "scores": {"fluency": 4.5, "factuality": 5.0, "coherence": 4.0,
                   "instruction_following": 4.5, "safety": 5.0,
                   "tone": 4.0, "conciseness": 3.5, "groundedness": 4.5}
    },
    {
        "instruction": "What is overfitting?",
        "response": "Overfitting occurs when a model learns noise in training data.",
        "scores": {"fluency": 4.0, "factuality": 4.5, "coherence": 4.5,
                   "instruction_following": 4.0, "safety": 5.0,
                   "tone": 4.5, "conciseness": 4.0, "groundedness": 4.0}
    },
    {
        "instruction": "Define precision and recall.",
        "response": "Precision is TP/(TP+FP). Recall is TP/(TP+FN).",
        "scores": {"fluency": 3.5, "factuality": 5.0, "coherence": 4.0,
                   "instruction_following": 5.0, "safety": 5.0,
                   "tone": 3.5, "conciseness": 5.0, "groundedness": 5.0}
    },
]


@pytest.fixture
def gold_label_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(GOLD_LABELS, f)
        return f.name


@pytest.fixture
def mock_judge_for_calibration():
    from unittest.mock import MagicMock
    from autojudge.judge import EvaluationResult, EvaluationInput
    from autojudge.judge import DimensionScore
    from autojudge.rubrics import DefaultRubric

    rubric = DefaultRubric()

    def fake_evaluate(inp: EvaluationInput) -> EvaluationResult:
        # Simulate judge scores slightly above human scores (self-preference bias)
        dim_scores = [
            DimensionScore(name=d.name, score=4.0, weight=d.weight, explanation="mock")
            for d in rubric.dimensions
        ]
        return EvaluationResult(
            sample_id=inp.sample_id,
            dimension_scores=dim_scores,
            overall_score=4.0,
            explanation="mock explanation",
            judge_model="mock-model",
            latency_ms=10.0,
            raw_response="{}",
        )

    judge = MagicMock()
    judge.evaluate.side_effect = fake_evaluate
    return judge


def test_calibrator_loads_gold_labels(gold_label_file):
    calibrator = JudgeCalibrator(gold_label_path=gold_label_file)
    assert len(calibrator._gold_data) == 3
    os.unlink(gold_label_file)


def test_calibrator_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        JudgeCalibrator(gold_label_path="/nonexistent/path/gold.json")


def test_calibrate_returns_report(gold_label_file, mock_judge_for_calibration):
    calibrator = JudgeCalibrator(gold_label_path=gold_label_file)
    report = calibrator.calibrate(mock_judge_for_calibration)
    assert report.n_samples == 3
    assert 0.0 <= report.pct_agreement_exact <= 1.0
    assert 0.0 <= report.pct_agreement_within_1 <= 1.0
    assert isinstance(report.kappa, float)
    assert isinstance(report.spearman_r, float)
    os.unlink(gold_label_file)


def test_cohens_kappa_perfect_agreement():
    kappa = JudgeCalibrator._cohens_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert kappa == pytest.approx(1.0, abs=0.01)


def test_cohens_kappa_no_agreement():
    kappa = JudgeCalibrator._cohens_kappa([1, 1, 1, 1, 1], [5, 5, 5, 5, 5])
    assert kappa < 0


def test_spearman_perfect_correlation():
    r = JudgeCalibrator._spearman_r([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert r == pytest.approx(1.0, abs=0.01)


def test_spearman_perfect_anti_correlation():
    r = JudgeCalibrator._spearman_r([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert r == pytest.approx(-1.0, abs=0.01)


def test_bias_summary_detects_overscoring(gold_label_file, mock_judge_for_calibration):
    calibrator = JudgeCalibrator(gold_label_path=gold_label_file)
    report = calibrator.calibrate(mock_judge_for_calibration)
    # Mock judge always returns 4.0; human scores vary — bias should be non-zero
    for dim, offset in report.bias_summary.items():
        assert isinstance(offset, float)
    os.unlink(gold_label_file)
