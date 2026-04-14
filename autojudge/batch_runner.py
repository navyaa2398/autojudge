"""
autojudge/batch_runner.py

High-throughput async batch evaluation engine.
Uses ThreadPoolExecutor for concurrent judge calls — safe because LLM API calls
are I/O-bound. Supports retry logic, progress tracking, and partial result saving.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from autojudge.judge import EvaluationInput, EvaluationResult

logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    results: list[EvaluationResult]
    failed_ids: list[str]
    total_samples: int
    successful: int
    failed: int
    elapsed_seconds: float
    throughput_per_hour: float

    def to_jsonl(self, path: str) -> None:
        """Save results as JSONL — one JSON object per line."""
        with open(path, "w") as f:
            for r in self.results:
                f.write(json.dumps(r.to_dict()) + "\n")
        logger.info(f"Saved {len(self.results)} results to {path}")

    def summary(self) -> str:
        return (
            f"BatchResult: {self.successful}/{self.total_samples} successful "
            f"| {self.failed} failed "
            f"| {self.elapsed_seconds:.1f}s elapsed "
            f"| {self.throughput_per_hour:.0f} samples/hour"
        )


class BatchRunner:
    """
    Concurrent batch evaluation runner.

    Args:
        judge: LLMJudge instance
        concurrency: Number of parallel evaluation threads
        retry_attempts: How many times to retry a failed evaluation
        retry_delay_seconds: Seconds to wait between retries
        on_progress: Optional callback called after each completed sample
    """

    def __init__(
        self,
        judge,
        concurrency: int = 16,
        retry_attempts: int = 3,
        retry_delay_seconds: float = 2.0,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ):
        self.judge = judge
        self.concurrency = concurrency
        self.retry_attempts = retry_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.on_progress = on_progress

    def run(
        self,
        samples: list[EvaluationInput],
        output_path: Optional[str] = None,
    ) -> BatchResult:
        """
        Evaluate all samples concurrently.

        Args:
            samples: List of EvaluationInput objects
            output_path: Optional JSONL file path to stream results to as they complete

        Returns:
            BatchResult with all completed evaluations
        """
        results: list[EvaluationResult] = []
        failed_ids: list[str] = []
        t0 = time.monotonic()

        output_file = open(output_path, "w") if output_path else None
        completed = 0

        try:
            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                future_to_sample = {
                    executor.submit(self._evaluate_with_retry, sample): sample
                    for sample in samples
                }

                for future in as_completed(future_to_sample):
                    sample = future_to_sample[future]
                    completed += 1
                    try:
                        result = future.result()
                        results.append(result)
                        if output_file:
                            output_file.write(json.dumps(result.to_dict()) + "\n")
                            output_file.flush()
                    except Exception as e:
                        sid = sample.sample_id or "unknown"
                        logger.error(f"Sample {sid} failed after all retries: {e}")
                        failed_ids.append(sid)

                    if self.on_progress:
                        self.on_progress(completed, len(samples))

                    if completed % 100 == 0:
                        elapsed = time.monotonic() - t0
                        rate = completed / elapsed * 3600
                        logger.info(f"Progress: {completed}/{len(samples)} | {rate:.0f} samples/hr")

        finally:
            if output_file:
                output_file.close()

        elapsed = time.monotonic() - t0
        throughput = len(results) / elapsed * 3600 if elapsed > 0 else 0

        batch_result = BatchResult(
            results=results,
            failed_ids=failed_ids,
            total_samples=len(samples),
            successful=len(results),
            failed=len(failed_ids),
            elapsed_seconds=elapsed,
            throughput_per_hour=throughput,
        )
        logger.info(batch_result.summary())
        return batch_result

    def _evaluate_with_retry(self, sample: EvaluationInput) -> EvaluationResult:
        """Evaluate a single sample with exponential backoff retry."""
        last_exception = None
        for attempt in range(1, self.retry_attempts + 1):
            try:
                return self.judge.evaluate(sample)
            except Exception as e:
                last_exception = e
                wait = self.retry_delay_seconds * (2 ** (attempt - 1))
                logger.warning(
                    f"Attempt {attempt}/{self.retry_attempts} failed for "
                    f"sample {sample.sample_id}: {e}. Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
        raise last_exception
