"""Configuration D: fixed pipeline.

Qwen extracts keywords once, then the toolkit functions run in a fixed order:
read text -> legend color -> find bar -> measure value along the axis.
No retries and no fallback to A: a failing step ends the question with
stop_reason `not_found:<step>`, `not_implemented:<step>` or `tool_error:<step>`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from PIL import Image

from chartlens import prompts
from chartlens.model.parsing import parse_keywords
from chartlens.schema import Sample
from chartlens.toolkit import ToolNotFound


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
        keywords = parse_keywords(raw)
        trace = {"keywords": keywords}
        result = {"raw_output": raw, "num_model_calls": 1, "trace": trace}
        if keywords is None:
            return {**result, "stop_reason": "keyword_parse_failed"}

        calls = 0
        step = "read_text"
        try:
            ocr = self.tools.read_text(image)
            calls += 1
            trace["ocr"] = _jsonable(ocr)

            step = "legend_color"
            color = None
            if keywords["series"] is not None:  # single-series charts have no legend
                color = self.tools.legend_color(image, ocr, keywords["series"])
                calls += 1
            trace["color"] = list(color) if color else None

            step = "find_bar"
            bar = self.tools.find_bar(image, ocr, keywords["category"], color)
            calls += 1
            trace["bar"] = _jsonable(bar)
            trace["bar_image"] = self._save(getattr(bar, "annotated", None), sample.qid)

            step = "measure_value"
            value = float(self.tools.measure_value(image, ocr, bar))
            calls += 1
        except ToolNotFound as e:
            return {**result, "num_tool_calls": calls, "stop_reason": f"not_found:{step}", "error": str(e)}
        except NotImplementedError as e:
            return {**result, "num_tool_calls": calls, "stop_reason": f"not_implemented:{step}", "error": str(e)}
        except Exception as e:
            return {**result, "num_tool_calls": calls, "stop_reason": f"tool_error:{step}", "error": repr(e)}

        return {**result, "prediction": value, "num_tool_calls": calls, "stop_reason": "answered"}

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
