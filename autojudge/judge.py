"""
autojudge/judge.py

Core LLMJudge class — orchestrates prompt construction, model calls,
response parsing, and score aggregation for a single evaluation.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from autojudge.rubrics import Rubric, DefaultRubric
from autojudge.prompts.reference_free import build_reference_free_prompt
from autojudge.prompts.reference_based import build_reference_based_prompt

logger = logging.getLogger(__name__)


@dataclass
class EvaluationInput:
    instruction: str
    response: str
    reference: Optional[str] = None
    sample_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class DimensionScore:
    name: str
    score: float
    weight: float
    explanation: str


@dataclass
class EvaluationResult:
    sample_id: Optional[str]
    dimension_scores: list[DimensionScore]
    overall_score: float
    explanation: str
    judge_model: str
    latency_ms: float
    raw_response: str

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "overall_score": self.overall_score,
            "dimension_scores": [
                {"name": d.name, "score": d.score, "weight": d.weight, "explanation": d.explanation}
                for d in self.dimension_scores
            ],
            "explanation": self.explanation,
            "judge_model": self.judge_model,
            "latency_ms": self.latency_ms,
        }

    def __repr__(self) -> str:
        dims = ", ".join(f"{d.name}={d.score:.1f}" for d in self.dimension_scores)
        return f"EvaluationResult(overall={self.overall_score:.2f}, [{dims}])"


class LLMJudge:
    """
    LLM-as-a-Judge evaluator.

    Supports reference-based and reference-free evaluation modes.
    Parses structured JSON scores from the judge LLM and computes
    weighted aggregate scores across rubric dimensions.

    Args:
        model: Judge model identifier (e.g. "gpt-4o", "claude-3-5-sonnet-20241022")
        rubric: Rubric instance defining evaluation dimensions and weights
        client: Optional pre-initialized LLM client. If None, initializes from env.
        temperature: Sampling temperature for the judge (default 0.0 for determinism)
        max_tokens: Max tokens for judge response
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        rubric: Optional[Rubric] = None,
        client=None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.rubric = rubric or DefaultRubric()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or self._init_client()

    def _init_client(self):
        """Initialize the appropriate LLM client based on model prefix."""
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            try:
                from openai import OpenAI
                return OpenAI()
            except ImportError:
                raise ImportError("openai package required for GPT models: pip install openai")

        if self.model.startswith("claude"):
            try:
                import anthropic
                return anthropic.Anthropic()
            except ImportError:
                raise ImportError("anthropic package required: pip install anthropic")

        raise ValueError(f"Unsupported model prefix for model: {self.model}")

    def evaluate(self, input: EvaluationInput) -> EvaluationResult:
        """
        Run a single evaluation.

        Args:
            input: EvaluationInput containing instruction, response, and optional reference

        Returns:
            EvaluationResult with per-dimension scores and weighted overall score
        """
        if input.reference:
            prompt = build_reference_based_prompt(input, self.rubric)
        else:
            prompt = build_reference_free_prompt(input, self.rubric)

        t0 = time.monotonic()
        raw = self._call_judge(prompt)
        latency_ms = (time.monotonic() - t0) * 1000

        parsed = self._parse_response(raw)
        dimension_scores = self._build_dimension_scores(parsed)
        overall = self._compute_weighted_score(dimension_scores)

        return EvaluationResult(
            sample_id=input.sample_id,
            dimension_scores=dimension_scores,
            overall_score=overall,
            explanation=parsed.get("overall_explanation", ""),
            judge_model=self.model,
            latency_ms=latency_ms,
            raw_response=raw,
        )

    def _call_judge(self, prompt: str) -> str:
        """Call the underlying LLM and return the raw text response."""
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content

        if self.model.startswith("claude"):
            response = self._client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.content[0].text

        raise ValueError(f"Unsupported model: {self.model}")

    def _parse_response(self, raw: str) -> dict:
        """Extract JSON scores from judge response, with graceful fallback."""
        # Try to find JSON block in response
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            logger.warning("No JSON found in judge response, returning empty scores.")
            return {}
        try:
            return json.loads(raw[start:end])
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse judge JSON: {e}. Raw: {raw[:200]}")
            return {}

    def _build_dimension_scores(self, parsed: dict) -> list[DimensionScore]:
        scores = []
        for dim in self.rubric.dimensions:
            dim_data = parsed.get(dim.name, {})
            score = float(dim_data.get("score", 3.0))  # default to midpoint on parse failure
            explanation = dim_data.get("explanation", "")
            scores.append(DimensionScore(
                name=dim.name,
                score=score,
                weight=dim.weight,
                explanation=explanation,
            ))
        return scores

    def _compute_weighted_score(self, dimension_scores: list[DimensionScore]) -> float:
        total_weight = sum(d.weight for d in dimension_scores)
        if total_weight == 0:
            return 0.0
        weighted_sum = sum(d.score * d.weight for d in dimension_scores)
        return round(weighted_sum / total_weight, 4)
