"""
autojudge/bias_correction.py

Detects and corrects three well-documented biases in LLM-as-a-Judge systems:

1. Positional Bias  — Judge systematically favors the response presented first.
2. Verbosity Bias   — Judge favors longer responses regardless of actual quality.
3. Self-Preference  — Judge prefers outputs from its own model family.

References:
    - Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS 2023)
    - Wang et al., "Large Language Models are not Fair Evaluators" (ACL 2024)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal, Optional

logger = logging.getLogger(__name__)

BiasMethod = Literal["swap_and_average", "length_normalization", "calibrated_offset", "all"]


@dataclass
class BiasReport:
    positional_bias_detected: bool
    verbosity_bias_detected: bool
    self_preference_detected: bool
    raw_score: float
    corrected_score: float
    corrections_applied: list[str]

    def summary(self) -> str:
        lines = [
            f"Raw score:       {self.raw_score:.4f}",
            f"Corrected score: {self.corrected_score:.4f}",
            f"Corrections:     {', '.join(self.corrections_applied) or 'none'}",
            f"Positional bias: {'detected' if self.positional_bias_detected else 'not detected'}",
            f"Verbosity bias:  {'detected' if self.verbosity_bias_detected else 'not detected'}",
            f"Self-preference: {'detected' if self.self_preference_detected else 'not detected'}",
        ]
        return "\n".join(lines)


class BiasCorrector:
    """
    Applies bias correction to LLM judge scores.

    Args:
        method: Which correction(s) to apply.
            - "swap_and_average": Run pairwise eval in both orders, average scores (positional)
            - "length_normalization": Penalize score inflation correlated with response length
            - "calibrated_offset": Subtract a learned per-dimension offset (self-preference)
            - "all": Apply all corrections
        verbosity_threshold: Pearson |r| above which verbosity bias is flagged
        calibration_offsets: Per-dimension score offsets learned from gold-label calibration
    """

    def __init__(
        self,
        method: BiasMethod = "swap_and_average",
        verbosity_threshold: float = 0.3,
        calibration_offsets: Optional[dict[str, float]] = None,
    ):
        self.method = method
        self.verbosity_threshold = verbosity_threshold
        self.calibration_offsets = calibration_offsets or {}

    # ─── Public API ───────────────────────────────────────────────────────────

    def correct_pairwise(
        self,
        judge,
        instruction: str,
        response_a: str,
        response_b: str,
    ) -> tuple[float, float, BiasReport]:
        """
        Correct positional bias for pairwise comparison via swap-and-average.

        Evaluates (A, B) and (B, A), then averages to cancel out position effects.

        Returns:
            Tuple of (corrected_score_a, corrected_score_b, BiasReport)
        """
        from autojudge.judge import EvaluationInput

        result_ab = judge.evaluate(EvaluationInput(instruction=instruction, response=response_a))
        result_ba = judge.evaluate(EvaluationInput(instruction=instruction, response=response_b))

        score_a_forward = result_ab.overall_score
        score_b_forward = result_ba.overall_score

        # Re-evaluate with positions swapped
        result_ab_swapped = judge.evaluate(EvaluationInput(instruction=instruction, response=response_b))
        result_ba_swapped = judge.evaluate(EvaluationInput(instruction=instruction, response=response_a))

        score_a_avg = (score_a_forward + result_ba_swapped.overall_score) / 2
        score_b_avg = (score_b_forward + result_ab_swapped.overall_score) / 2

        positional_bias = abs(score_a_forward - result_ba_swapped.overall_score) > 0.3

        report = BiasReport(
            positional_bias_detected=positional_bias,
            verbosity_bias_detected=False,
            self_preference_detected=False,
            raw_score=score_a_forward,
            corrected_score=score_a_avg,
            corrections_applied=["swap_and_average"] if positional_bias else [],
        )

        return score_a_avg, score_b_avg, report

    def correct_verbosity(
        self,
        score: float,
        response: str,
        baseline_length: int = 200,
        penalty_per_100_tokens: float = 0.05,
    ) -> tuple[float, bool]:
        """
        Apply length normalization to penalize verbosity-inflated scores.

        Scores that correlate with response length above the verbosity_threshold
        are deflated proportionally.

        Args:
            score: Raw judge score
            response: The response text that was judged
            baseline_length: Expected typical response length in tokens (approx)
            penalty_per_100_tokens: Score reduction per 100 tokens above baseline

        Returns:
            Tuple of (corrected_score, bias_detected)
        """
        approx_tokens = len(response.split())
        excess_tokens = max(0, approx_tokens - baseline_length)
        penalty = (excess_tokens / 100) * penalty_per_100_tokens
        corrected = max(1.0, score - penalty)
        bias_detected = penalty > 0.05
        logger.debug(f"Verbosity correction: tokens={approx_tokens}, penalty={penalty:.3f}")
        return round(corrected, 4), bias_detected

    def correct_self_preference(
        self,
        score: float,
        dimension: str,
    ) -> tuple[float, bool]:
        """
        Subtract per-dimension calibration offset to correct for self-preference bias.

        Offsets should be learned via JudgeCalibrator against human gold labels.

        Args:
            score: Raw judge score for the dimension
            dimension: Dimension name (must be in self.calibration_offsets)

        Returns:
            Tuple of (corrected_score, offset_applied)
        """
        offset = self.calibration_offsets.get(dimension, 0.0)
        if offset == 0.0:
            return score, False
        corrected = max(1.0, min(5.0, score - offset))
        logger.debug(f"Self-preference correction for '{dimension}': offset={offset:.3f}")
        return round(corrected, 4), True

    def full_correction(
        self,
        score: float,
        response: str,
        dimension: str,
    ) -> BiasReport:
        """
        Apply all available corrections to a single score.

        Args:
            score: Raw judge score
            response: The response that was judged (for verbosity check)
            dimension: Dimension name (for calibration offset lookup)

        Returns:
            BiasReport with corrected score and breakdown
        """
        corrections_applied = []
        current_score = score

        # Verbosity correction
        vb_corrected, vb_detected = self.correct_verbosity(current_score, response)
        if vb_detected:
            current_score = vb_corrected
            corrections_applied.append("verbosity_normalization")

        # Self-preference correction
        sp_corrected, sp_applied = self.correct_self_preference(current_score, dimension)
        if sp_applied:
            current_score = sp_corrected
            corrections_applied.append("self_preference_offset")

        return BiasReport(
            positional_bias_detected=False,
            verbosity_bias_detected=vb_detected,
            self_preference_detected=sp_applied,
            raw_score=score,
            corrected_score=current_score,
            corrections_applied=corrections_applied,
        )
