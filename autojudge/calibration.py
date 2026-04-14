"""
autojudge/calibration.py

Judge calibration: evaluates judge agreement against human gold-standard labels
and produces Cohen's kappa, Spearman correlation, and per-dimension bias offsets.
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CalibrationReport:
    n_samples: int
    kappa: float                          # Cohen's kappa (agreement)
    spearman_r: float                     # Rank correlation
    mean_absolute_error: float
    per_dimension_mae: dict[str, float]
    bias_summary: dict[str, float]        # Per-dimension avg offset (judge - human)
    pct_agreement_exact: float            # % exact score matches
    pct_agreement_within_1: float         # % within ±1 point

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "kappa": round(self.kappa, 4),
            "spearman_r": round(self.spearman_r, 4),
            "mean_absolute_error": round(self.mean_absolute_error, 4),
            "per_dimension_mae": {k: round(v, 4) for k, v in self.per_dimension_mae.items()},
            "bias_summary": {k: round(v, 4) for k, v in self.bias_summary.items()},
            "pct_agreement_exact": round(self.pct_agreement_exact, 4),
            "pct_agreement_within_1": round(self.pct_agreement_within_1, 4),
        }

    def summary(self) -> str:
        lines = [
            f"Calibration Report ({self.n_samples} samples)",
            f"  Cohen's kappa:       {self.kappa:.4f}  {'(good)' if self.kappa > 0.6 else '(needs improvement)'}",
            f"  Spearman r:          {self.spearman_r:.4f}",
            f"  MAE:                 {self.mean_absolute_error:.4f}",
            f"  Exact agreement:     {self.pct_agreement_exact*100:.1f}%",
            f"  Within-1 agreement: {self.pct_agreement_within_1*100:.1f}%",
            "  Per-dimension bias (judge score - human score):",
        ]
        for dim, offset in self.bias_summary.items():
            direction = "overscores" if offset > 0 else "underscores"
            lines.append(f"    {dim}: {offset:+.3f} ({direction})")
        return "\n".join(lines)


class JudgeCalibrator:
    """
    Calibrates an LLMJudge instance against a gold-label dataset.

    The gold label file should be a JSON array of objects with keys:
        - instruction: str
        - response: str
        - reference: str (optional)
        - scores: {dimension_name: float, ...}

    Example:
        [
            {
                "instruction": "Explain photosynthesis.",
                "response": "Photosynthesis is ...",
                "scores": {"fluency": 4.5, "factuality": 5.0, "coherence": 4.0, ...}
            },
            ...
        ]

    Args:
        gold_label_path: Path to the gold labels JSON file
    """

    def __init__(self, gold_label_path: str):
        self.gold_label_path = Path(gold_label_path)
        self._gold_data = self._load_gold_labels()

    def _load_gold_labels(self) -> list[dict]:
        if not self.gold_label_path.exists():
            raise FileNotFoundError(f"Gold label file not found: {self.gold_label_path}")
        with open(self.gold_label_path) as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} gold label samples from {self.gold_label_path}")
        return data

    def calibrate(self, judge, n_samples: Optional[int] = None) -> CalibrationReport:
        """
        Run calibration: score all (or a sample of) gold examples with the judge,
        then compare to human labels.

        Args:
            judge: LLMJudge instance to calibrate
            n_samples: If set, randomly sample this many examples from the gold set

        Returns:
            CalibrationReport with kappa, correlation, MAE, and bias offsets
        """
        from autojudge.judge import EvaluationInput

        gold = self._gold_data
        if n_samples and n_samples < len(gold):
            gold = random.sample(gold, n_samples)

        judge_scores = []    # list of dicts: {dim: score}
        human_scores = []    # list of dicts: {dim: score}

        for i, item in enumerate(gold):
            inp = EvaluationInput(
                instruction=item["instruction"],
                response=item["response"],
                reference=item.get("reference"),
                sample_id=str(i),
            )
            try:
                result = judge.evaluate(inp)
                j_scores = {d.name: d.score for d in result.dimension_scores}
                judge_scores.append(j_scores)
                human_scores.append(item["scores"])
            except Exception as e:
                logger.warning(f"Evaluation failed for sample {i}: {e}")
                continue

        if not judge_scores:
            raise RuntimeError("No samples successfully evaluated during calibration.")

        return self._compute_metrics(judge_scores, human_scores)

    def _compute_metrics(
        self,
        judge_scores: list[dict],
        human_scores: list[dict],
    ) -> CalibrationReport:
        dimensions = list(judge_scores[0].keys())
        n = len(judge_scores)

        # Flatten all scores into parallel lists
        all_judge = []
        all_human = []
        per_dim_judge: dict[str, list] = {d: [] for d in dimensions}
        per_dim_human: dict[str, list] = {d: [] for d in dimensions}

        for j, h in zip(judge_scores, human_scores):
            for d in dimensions:
                jv = j.get(d, 3.0)
                hv = h.get(d, 3.0)
                all_judge.append(jv)
                all_human.append(hv)
                per_dim_judge[d].append(jv)
                per_dim_human[d].append(hv)

        # Mean absolute error
        mae = sum(abs(j - h) for j, h in zip(all_judge, all_human)) / len(all_judge)
        per_dim_mae = {
            d: sum(abs(j - h) for j, h in zip(per_dim_judge[d], per_dim_human[d])) / n
            for d in dimensions
        }

        # Bias offsets (positive = judge overscores vs human)
        bias_summary = {
            d: sum(j - h for j, h in zip(per_dim_judge[d], per_dim_human[d])) / n
            for d in dimensions
        }

        # Exact and within-1 agreement
        exact = sum(1 for j, h in zip(all_judge, all_human) if round(j) == round(h)) / len(all_judge)
        within1 = sum(1 for j, h in zip(all_judge, all_human) if abs(j - h) <= 1.0) / len(all_judge)

        # Cohen's kappa (linear weighted, rounded to nearest integer)
        kappa = self._cohens_kappa(
            [round(v) for v in all_judge],
            [round(v) for v in all_human],
            min_rating=1,
            max_rating=5,
        )

        # Spearman rank correlation
        spearman = self._spearman_r(all_judge, all_human)

        return CalibrationReport(
            n_samples=n,
            kappa=kappa,
            spearman_r=spearman,
            mean_absolute_error=mae,
            per_dimension_mae=per_dim_mae,
            bias_summary=bias_summary,
            pct_agreement_exact=exact,
            pct_agreement_within_1=within1,
        )

    @staticmethod
    def _cohens_kappa(
        rater_a: list[int],
        rater_b: list[int],
        min_rating: int = 1,
        max_rating: int = 5,
    ) -> float:
        """Linear weighted Cohen's kappa."""
        n_categories = max_rating - min_rating + 1
        n = len(rater_a)
        if n == 0:
            return 0.0

        weight_matrix = [
            [1 - abs(i - j) / (n_categories - 1) for j in range(n_categories)]
            for i in range(n_categories)
        ]

        observed_matrix = [[0] * n_categories for _ in range(n_categories)]
        for a, b in zip(rater_a, rater_b):
            i = max(0, min(a - min_rating, n_categories - 1))
            j = max(0, min(b - min_rating, n_categories - 1))
            observed_matrix[i][j] += 1

        row_marginals = [sum(observed_matrix[i]) / n for i in range(n_categories)]
        col_marginals = [sum(observed_matrix[i][j] for i in range(n_categories)) / n for j in range(n_categories)]

        po = sum(
            weight_matrix[i][j] * observed_matrix[i][j] / n
            for i in range(n_categories)
            for j in range(n_categories)
        )
        pe = sum(
            weight_matrix[i][j] * row_marginals[i] * col_marginals[j]
            for i in range(n_categories)
            for j in range(n_categories)
        )

        if pe == 1.0:
            return 1.0
        return round((po - pe) / (1 - pe), 4)

    @staticmethod
    def _spearman_r(x: list[float], y: list[float]) -> float:
        """Spearman rank correlation coefficient."""
        n = len(x)
        if n < 2:
            return 0.0

        def rank(arr):
            sorted_idx = sorted(range(n), key=lambda i: arr[i])
            ranks = [0.0] * n
            for rank_val, idx in enumerate(sorted_idx):
                ranks[idx] = rank_val + 1
            return ranks

        rx, ry = rank(x), rank(y)
        mx = sum(rx) / n
        my = sum(ry) / n
        num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
        den = math.sqrt(
            sum((rx[i] - mx) ** 2 for i in range(n)) *
            sum((ry[i] - my) ** 2 for i in range(n))
        )
        return round(num / den, 4) if den > 0 else 0.0
