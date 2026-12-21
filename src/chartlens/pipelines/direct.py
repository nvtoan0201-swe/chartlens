"""Configuration A: direct answer. Original image + question -> short numeric answer."""

from __future__ import annotations

from chartlens import prompts
from chartlens.model.parsing import parse_number
from chartlens.schema import Sample


class DirectAnswer:
    name = "A"

    def __init__(self, model):
        self.model = model

    def __call__(self, sample: Sample) -> dict:
        raw = self.model.ask(sample.load_image(), prompts.DIRECT_ANSWER.format(question=sample.question))
        value = parse_number(raw)
        return {
            "prediction": value,
            "raw_output": raw,
            "num_model_calls": 1,
            "stop_reason": "answered" if value is not None else "no_number",
        }
