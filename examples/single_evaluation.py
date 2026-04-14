"""
examples/single_evaluation.py

Run a single LLM-as-a-Judge evaluation.

Usage:
    OPENAI_API_KEY=your_key python examples/single_evaluation.py
"""

from autojudge import LLMJudge, EvaluationInput
from autojudge.rubrics import DefaultRubric

judge = LLMJudge(model="gpt-4o", rubric=DefaultRubric())

inp = EvaluationInput(
    instruction="Explain what gradient descent is and why it is used in machine learning.",
    response=(
        "Gradient descent is an iterative optimization algorithm used to minimize a loss function "
        "by computing the gradient of the function with respect to the model parameters and updating "
        "the parameters in the direction opposite to the gradient. It is foundational to training "
        "deep learning models because it allows us to efficiently navigate high-dimensional parameter spaces."
    ),
    sample_id="demo-001",
)

result = judge.evaluate(inp)

print(result)
print(f"\nOverall score: {result.overall_score:.2f}")
print(f"Latency:       {result.latency_ms:.1f}ms")
print(f"\nDimension breakdown:")
for d in result.dimension_scores:
    print(f"  {d.name:<25} {d.score:.1f}  (weight={d.weight})  {d.explanation[:60]}")
print(f"\nSummary: {result.explanation}")
