"""autojudge/prompts/reference_based.py"""

from __future__ import annotations


def build_reference_based_prompt(input, rubric) -> str:
    dims_desc = rubric.to_prompt_description()
    dim_names = rubric.dimension_names()

    json_schema = "\n".join([
        f'  "{name}": {{"score": <float {rubric.get_dimension(name).scale_min}-{rubric.get_dimension(name).scale_max}>, "explanation": "<brief reason>"}}'
        for name in dim_names
    ])

    return f"""You are a precise and impartial evaluator of AI-generated text. Your task is to evaluate a response by comparing it to a gold-standard reference answer.

## Instruction
{input.instruction}

## Reference Answer (Gold Standard)
{input.reference}

## Response to Evaluate
{input.response}

## Evaluation Rubric
Evaluate the response relative to the reference on the following dimensions:
{dims_desc}

## Output Format
Respond ONLY with a valid JSON object. Do not include any text outside the JSON.

{{
{json_schema},
  "overall_explanation": "<2-3 sentence summary comparing response to reference>"
}}"""
