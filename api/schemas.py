"""api/schemas.py"""
from pydantic import BaseModel
from typing import Optional

class EvaluateRequest(BaseModel):
    instruction: str
    response: str
    reference: Optional[str] = None
    rubric: str = "default"
    sample_id: Optional[str] = None

class DimensionScoreOut(BaseModel):
    name: str
    score: float
    weight: float
    explanation: str

class EvaluateResponse(BaseModel):
    sample_id: Optional[str]
    overall_score: float
    dimension_scores: list[DimensionScoreOut]
    explanation: str
    judge_model: str
    latency_ms: float
