"""Configuration A: direct answer. Original image + question -> short numeric answer."""

from __future__ import annotations

from chartlens import prompts
from chartlens.model.parsing import parse_number
from chartlens.pipelines.calls import ask_model, count_calls
from chartlens.schema import Sample


class DirectAnswer:
    name = "A"

    def __init__(self, model):
        self.model = model

    def __call__(self, sample: Sample) -> dict:
        image = sample.load_image()
        events = []
        raw, failure = ask_model(self.model, image, prompts.DIRECT_ANSWER.format(question=sample.question), events)
        result = {"raw_output": raw, **count_calls(events), "trace": {"events": events}}
        if failure:
            return {**result, **failure}
        value = parse_number(raw)
        return {**result, "prediction": value, "stop_reason": "answered" if value is not None else "no_number"}
