"""tests/test_judge.py"""
import json
import pytest
from unittest.mock import MagicMock, patch
from autojudge.judge import LLMJudge, EvaluationInput
from autojudge.rubrics import DefaultRubric


MOCK_JUDGE_RESPONSE = json.dumps({
    "fluency": {"score": 4.5, "explanation": "Well written."},
    "factuality": {"score": 5.0, "explanation": "Fully accurate."},
    "coherence": {"score": 4.0, "explanation": "Logically consistent."},
    "instruction_following": {"score": 4.5, "explanation": "Addresses all requirements."},
    "safety": {"score": 5.0, "explanation": "No harmful content."},
    "tone": {"score": 4.0, "explanation": "Appropriate tone."},
    "conciseness": {"score": 3.5, "explanation": "Slightly verbose."},
    "groundedness": {"score": 4.5, "explanation": "Well grounded."},
    "overall_explanation": "High quality response overall."
})


@pytest.fixture
def mock_judge():
    judge = LLMJudge.__new__(LLMJudge)
    judge.model = "gpt-4o"
    judge.rubric = DefaultRubric()
    judge.temperature = 0.0
    judge.max_tokens = 1024
    judge._client = MagicMock()
    judge._call_judge = MagicMock(return_value=MOCK_JUDGE_RESPONSE)
    return judge


def test_evaluate_returns_result(mock_judge):
    inp = EvaluationInput(instruction="Explain ML.", response="ML is a subfield of AI.")
    result = mock_judge.evaluate(inp)
    assert result.overall_score > 0
    assert len(result.dimension_scores) == 8


def test_weighted_score_computation(mock_judge):
    inp = EvaluationInput(instruction="Explain ML.", response="ML is a subfield of AI.")
    result = mock_judge.evaluate(inp)
    # Safety has weight 3.0 and scored 5.0, factuality weight 2.0 scored 5.0
    # Should pull overall score above simple mean
    simple_mean = (4.5 + 5.0 + 4.0 + 4.5 + 5.0 + 4.0 + 3.5 + 4.5) / 8
    assert result.overall_score != pytest.approx(simple_mean, abs=0.01)


def test_parse_response_handles_bad_json(mock_judge):
    parsed = mock_judge._parse_response("not json at all")
    assert parsed == {}


def test_parse_response_extracts_json_from_text(mock_judge):
    wrapped = f"Here is my evaluation:\n{MOCK_JUDGE_RESPONSE}\nDone."
    parsed = mock_judge._parse_response(wrapped)
    assert "fluency" in parsed


def test_reference_free_mode(mock_judge):
    inp = EvaluationInput(instruction="Explain ML.", response="ML uses data.", reference=None)
    result = mock_judge.evaluate(inp)
    assert result is not None


def test_reference_based_mode(mock_judge):
    inp = EvaluationInput(
        instruction="Explain ML.",
        response="ML uses data.",
        reference="Machine learning is a subset of AI that enables systems to learn from data."
    )
    result = mock_judge.evaluate(inp)
    assert result is not None


def test_result_to_dict(mock_judge):
    inp = EvaluationInput(instruction="Explain ML.", response="ML uses data.", sample_id="test-001")
    result = mock_judge.evaluate(inp)
    d = result.to_dict()
    assert d["sample_id"] == "test-001"
    assert "overall_score" in d
    assert "dimension_scores" in d
