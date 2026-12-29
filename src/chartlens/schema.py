"""Shared data types. Every configuration reads `Sample`s and writes
one prediction record per question with the keys in `RECORD_DEFAULTS`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chartlens.io import read_jsonl

# Keys every pipeline record must have. Pipelines return a subset; the runner fills
# the rest and adds `qid`, `config`, `chart_type`, `latency_s` (wall clock, includes
# network and server queueing for remote runs), plus the V7 fields `dataset`, `id`,
# `status`, `latency_ms`, `model_calls` and `tool_calls`.
RECORD_DEFAULTS = {
    "prediction": None,      # float, or None when no valid answer (scored as wrong)
    "raw_output": None,      # last raw model text
    "num_model_calls": 0,
    "num_tool_calls": 0,
    "model_time_s": None,    # generation time only; filled by the runner when given the model
    "stop_reason": None,     # e.g. answered, no_number, not_found:locate_bar, oom, error
    "error": None,
    "trace": {},             # `events` (one entry per call) and intermediate results
}


@dataclass
class Sample:
    qid: str
    image: str               # resolved path
    question: str
    chart_type: str | None = None
    split: str | None = None

    def load_image(self) -> Image.Image:
        return Image.open(self.image).convert("RGB")


def load_samples(questions: str | Path, image_root: str | Path, split: str = "all") -> list[Sample]:
    samples = []
    for r in read_jsonl(questions):
        if split != "all" and r.get("split") != split:
            continue
        image = Path(r["image"])
        if not image.is_absolute():
            image = Path(image_root) / image
        samples.append(Sample(
            qid=str(r["qid"]), image=str(image), question=r["question"],
            chart_type=r.get("chart_type"), split=r.get("split"),
        ))
    return samples
