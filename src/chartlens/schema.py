"""Shared data types. Every configuration reads `Sample`s and writes
one prediction record per question with the keys in `RECORD_DEFAULTS`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chartlens.io import read_jsonl

# Keys every pipeline record must have. Pipelines return a subset; the runner fills
# the rest and adds `qid`, `config`, `chart_type`, `latency_s` (wall clock, includes
# network and server queueing for remote runs).
RECORD_DEFAULTS = {
    "prediction": None,      # float, or None when no valid answer (scored as wrong)
    "raw_output": None,      # last raw model text
    "num_model_calls": 0,
    "num_tool_calls": 0,
    "model_time_s": None,    # generation time only; filled by the runner when given the model
    "stop_reason": None,     # e.g. answered, no_number, not_found:find_bar, oom, error
    "error": None,
    "trace": {},             # configuration-specific intermediate results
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
    seen = set()
    for r in read_jsonl(questions, strict=True):
        if split != "all" and r.get("split", split) != split:
            continue
        # Each V7 file is one split. Legacy files can contain both splits.
        key = r.get("id", r.get("qid"))
        if type(key) not in (int, str) or not str(key).strip():
            raise ValueError(f"{questions}: missing or invalid id")
        qid = str(key)
        if "qid" in r and qid != str(r["qid"]):
            raise ValueError(f"{questions}: conflicting id and qid for {qid}")
        if qid in seen:
            raise ValueError(f"{questions}: duplicate id {qid}")
        seen.add(qid)
        for field in ("image", "question"):
            if not isinstance(r.get(field), str) or not r[field].strip():
                raise ValueError(f"{questions}: invalid {field} for {qid}")
        image = Path(r["image"])
        if not image.is_absolute():
            image = Path(image_root) / image
        if not image.is_file():
            raise FileNotFoundError(f"{qid}: missing image {image}")
        samples.append(Sample(
            qid=qid, image=str(image), question=r["question"],
            split=r.get("split", split if split != "all" else None),
        ))
    if not samples:
        raise ValueError(f"{questions}: no questions for split {split}")
    return samples
