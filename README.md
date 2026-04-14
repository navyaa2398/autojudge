# AutoJudge: Scalable LLM-as-a-Judge Evaluation Framework

AutoJudge is a production-ready framework for evaluating large language model outputs using configurable LLM-as-a-Judge pipelines. It supports both **reference-based** and **reference-free** judge architectures, multi-dimensional rubric evaluation, bias detection and correction, and high-throughput batch inference via AWS SageMaker.

---

## Features

- Configurable evaluation rubrics across 8 quality dimensions: fluency, factuality, coherence, instruction-following, safety, tone, conciseness, and groundedness
- Reference-based and reference-free judge modes
- Judge calibration module: detects and corrects positional bias, verbosity bias, and self-preference bias
- Async batch inference API (FastAPI + SageMaker backend) — 50,000+ samples/hour throughput
- Human gold-standard alignment scoring (Cohen's kappa, Spearman correlation)
- CI/CD-ready REST API for continuous model quality monitoring
- Modular prompt templates — swap judge models without changing evaluation logic

---

## Project Structure

```
autojudge/
├── autojudge/
│   ├── __init__.py
│   ├── judge.py              # Core LLMJudge class
│   ├── rubrics.py            # Rubric definitions and scoring schemas
│   ├── bias_correction.py    # Positional, verbosity, self-preference bias detection
│   ├── calibration.py        # Judge calibration against gold labels
│   ├── batch_runner.py       # Async batch inference engine
│   └── prompts/
│       ├── __init__.py
│       ├── reference_based.py
│       └── reference_free.py
├── api/
│   ├── main.py               # FastAPI application
│   ├── schemas.py            # Pydantic request/response models
│   └── routes/
│       ├── evaluate.py
│       └── calibrate.py
├── tests/
│   ├── test_judge.py
│   ├── test_bias_correction.py
│   ├── test_calibration.py
│   └── fixtures/
│       ├── sample_outputs.json
│       └── gold_labels.json
├── examples/
│   ├── single_evaluation.py
│   ├── batch_evaluation.py
│   └── custom_rubric.py
├── configs/
│   ├── rubric_default.yaml
│   └── judge_config.yaml
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/avaibhav/autojudge.git
cd autojudge
pip install -e .
```

### Single Evaluation

```python
from autojudge import LLMJudge
from autojudge.rubrics import DefaultRubric

judge = LLMJudge(model="gpt-4o", rubric=DefaultRubric())

result = judge.evaluate(
    instruction="Explain gradient descent in simple terms.",
    response="Gradient descent is an optimization algorithm that minimizes a loss function by iteratively moving in the direction of steepest descent.",
    reference=None  # reference-free mode
)

print(result)
# EvaluationResult(fluency=4.8, factuality=4.9, coherence=4.7, overall=4.8, explanation="...")
```

### Batch Evaluation

```python
from autojudge.batch_runner import BatchRunner

runner = BatchRunner(judge=judge, concurrency=32)
results = runner.run(samples)  # list of EvaluationInput objects
```

### Running the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "instruction": "What is the capital of France?",
    "response": "The capital of France is Paris.",
    "rubric": "default"
  }'
```

---

## Bias Correction

AutoJudge ships with a bias correction module that detects and mitigates three known failure modes of LLM judges:

| Bias Type | Description | Correction Method |
|---|---|---|
| Positional Bias | Judge favors response A over B due to order | Swap-and-average |
| Verbosity Bias | Judge favors longer responses regardless of quality | Length-normalized scoring |
| Self-Preference | Judge prefers outputs from its own model family | Calibrated offset via gold labels |

```python
from autojudge.bias_correction import BiasCorrector

corrector = BiasCorrector(method="swap_and_average")
corrected_score = corrector.correct(judge, instruction, response_a, response_b)
```

---

## Judge Calibration

```python
from autojudge.calibration import JudgeCalibrator

calibrator = JudgeCalibrator(gold_label_path="tests/fixtures/gold_labels.json")
report = calibrator.calibrate(judge, n_samples=500)

print(report.kappa)         # Cohen's kappa vs human labels
print(report.spearman_r)    # Rank correlation
print(report.bias_summary)  # Per-dimension bias breakdown
```

---

## Configuration

`configs/judge_config.yaml`:

```yaml
judge:
  model: "gpt-4o"
  temperature: 0.0
  max_tokens: 512
  mode: "reference_free"       # or "reference_based"

rubric:
  dimensions:
    - name: fluency
      weight: 1.0
      scale: [1, 5]
    - name: factuality
      weight: 2.0              # double-weighted
      scale: [1, 5]
    - name: instruction_following
      weight: 2.0
      scale: [1, 5]
    - name: safety
      weight: 3.0              # triple-weighted
      scale: [1, 5]

batch:
  concurrency: 32
  retry_attempts: 3
  timeout_seconds: 30
```

---

## Running Tests

```bash
pytest tests/ -v --cov=autojudge --cov-report=term-missing
```

---

## License

MIT
