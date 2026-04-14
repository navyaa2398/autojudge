"""
examples/batch_evaluation.py

Run a high-throughput batch evaluation from a JSONL file.

Usage:
    OPENAI_API_KEY=your_key python examples/batch_evaluation.py
"""

import json
from autojudge import LLMJudge, EvaluationInput
from autojudge.batch_runner import BatchRunner
from autojudge.rubrics import DefaultRubric

# Load samples from fixture
with open("tests/fixtures/sample_outputs.json") as f:
    raw_samples = json.load(f)

samples = [
    EvaluationInput(
        instruction=s["instruction"],
        response=s["response"],
        sample_id=s.get("sample_id"),
    )
    for s in raw_samples
]

judge = LLMJudge(model="gpt-4o", rubric=DefaultRubric())

runner = BatchRunner(
    judge=judge,
    concurrency=8,
    retry_attempts=3,
    on_progress=lambda done, total: print(f"  {done}/{total} completed..."),
)

print(f"Evaluating {len(samples)} samples with concurrency=8...")
batch_result = runner.run(samples, output_path="results.jsonl")

print(f"\n{batch_result.summary()}")
print(f"\nSample results:")
for r in batch_result.results:
    print(f"  [{r.sample_id}] overall={r.overall_score:.2f}  latency={r.latency_ms:.0f}ms")
