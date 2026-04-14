"""api/routes/evaluate.py"""
import os
from fastapi import APIRouter, HTTPException
from api.schemas import EvaluateRequest, EvaluateResponse, DimensionScoreOut
from autojudge import LLMJudge, EvaluationInput
from autojudge.rubrics import DefaultRubric, SummaryRubric, InstructionFollowingRubric

router = APIRouter()

RUBRIC_MAP = {
    "default": DefaultRubric,
    "summary": SummaryRubric,
    "instruction_following": InstructionFollowingRubric,
}

_judge_cache: dict[str, LLMJudge] = {}


def get_judge(rubric_name: str) -> LLMJudge:
    if rubric_name not in _judge_cache:
        rubric_cls = RUBRIC_MAP.get(rubric_name, DefaultRubric)
        model = os.getenv("JUDGE_MODEL", "gpt-4o")
        _judge_cache[rubric_name] = LLMJudge(model=model, rubric=rubric_cls())
    return _judge_cache[rubric_name]


@router.post("/", response_model=EvaluateResponse)
def evaluate(request: EvaluateRequest):
    if request.rubric not in RUBRIC_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown rubric '{request.rubric}'. Choose from: {list(RUBRIC_MAP.keys())}")

    judge = get_judge(request.rubric)
    inp = EvaluationInput(
        instruction=request.instruction,
        response=request.response,
        reference=request.reference,
        sample_id=request.sample_id,
    )
    result = judge.evaluate(inp)

    return EvaluateResponse(
        sample_id=result.sample_id,
        overall_score=result.overall_score,
        dimension_scores=[
            DimensionScoreOut(name=d.name, score=d.score, weight=d.weight, explanation=d.explanation)
            for d in result.dimension_scores
        ],
        explanation=result.explanation,
        judge_model=result.judge_model,
        latency_ms=result.latency_ms,
    )
