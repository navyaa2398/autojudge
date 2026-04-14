"""AutoJudge: Scalable LLM-as-a-Judge Evaluation Framework"""
from autojudge.judge import LLMJudge, EvaluationInput, EvaluationResult
from autojudge.rubrics import DefaultRubric, Rubric, Dimension

__version__ = "0.1.0"
__all__ = ["LLMJudge", "EvaluationInput", "EvaluationResult", "DefaultRubric", "Rubric", "Dimension"]
