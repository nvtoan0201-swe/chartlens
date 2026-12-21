"""Configuration D: fixed pipeline.

Qwen extracts keywords once, then the toolkit functions run in a fixed order:
read text -> legend color -> find bar -> read label -> measure only if missing or ambiguous.
No retries and no fallback to A: a failing step ends the question with
stop_reason `not_found:<step>`, `not_implemented:<step>` or `tool_error:<step>`.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from PIL import Image

from chartlens import prompts
from chartlens.model.parsing import validate_keywords
from chartlens.schema import Sample
from chartlens.toolkit import ToolNotFound, resolve_tool


class FixedPipeline:
    name = "D"

    def __init__(self, model, toolkit, artifact_dir: str | Path | None = None):
        """`toolkit`: module or object with the functions listed in chartlens.toolkit."""
        self.model = model
        self.tools = toolkit
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None

    def __call__(self, sample: Sample) -> dict:
        image = sample.load_image()
        raw = self.model.ask(image, prompts.KEYWORDS.format(question=sample.question))
        keywords, validation = validate_keywords(raw)
        steps = []
        trace = {"keywords": keywords, "validation": validation, "steps": steps}
        result = {"raw_output": raw, "num_model_calls": 1, "num_tool_calls": 0, "trace": trace}
        if keywords is None:
            return {**result, "stop_reason": "keyword_parse_failed"}

        def call(name, *args):
            func = resolve_tool(self.tools, name)
            event = {"tool": name, "executed": False}
            steps.append(event)
            if not callable(func):
                raise NotImplementedError(name)
            event["executed"] = True
            event["status"] = "ok"
            result["num_tool_calls"] += 1
            return func(image, *args)

        try:
            ocr = call("read_text")
            trace["ocr"] = _jsonable(ocr)

            color = None
            if keywords["series"] is not None:  # single-series charts have no legend
                color = call("get_color", ocr, keywords["series"])
            trace["color"] = list(color) if color else None

            bar = call("locate_bar", ocr, keywords["category"], color)
            trace["bar"] = _jsonable(bar)
            trace["bar_image"] = self._save(getattr(bar, "annotated", None), sample.qid)

            label = call("read_value_label", ocr, bar)
            status = label["status"]
            trace["label_status"] = status
            if status == "success":
                value = label["value"]
            elif status in ("missing", "ambiguous"):
                value = call("measure_value", ocr, bar)
            else:
                raise ValueError(label.get("error") or f"invalid label status: {status}")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("expected a finite numeric value")
            trace["value_source"] = steps[-1]["tool"]
            trace["value"] = float(value)
        except Exception as e:
            reason = "tool_error"
            if isinstance(e, ToolNotFound):
                reason = "not_found"
            elif isinstance(e, NotImplementedError):
                reason = "not_implemented"
            steps[-1].update(status=reason, error=str(e))
            return {**result, "stop_reason": f"{reason}:{steps[-1]['tool']}", "error": repr(e)}

        return {**result, "prediction": float(value), "stop_reason": "answered"}

    def _save(self, image, qid: str) -> str | None:
        if image is None or self.artifact_dir is None:
            return None
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        path = self.artifact_dir / f"{str(qid).replace('/', '_')}_bar.png"
        image.save(path)
        return str(path)


def _jsonable(x):
    """Best-effort JSON form of a tool result for the trace (images are dropped)."""
    if hasattr(x, "to_dict"):
        return x.to_dict()
    if dataclasses.is_dataclass(x):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not isinstance(v, Image.Image)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)
