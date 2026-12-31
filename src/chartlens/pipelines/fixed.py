"""Configuration D: fixed pipeline.

Qwen extracts keywords once, then the toolkit functions run in a fixed order:
read text -> legend color -> locate bar -> read the printed label.
The legend color step is skipped when all bars in the image share one color (single series),
whatever series name Qwen returned: such charts may have no legend.
If the printed labels show that Qwen put the two keywords in each other's field, they are swapped.
The value is measured along the axis only when the label is missing or ambiguous.
No retries and no fallback to A: a failing step ends the question with
stop_reason `not_found:<step>`, `not_implemented:<step>` or `tool_error:<step>`.
"""

from __future__ import annotations

import dataclasses
import math
import unicodedata
from pathlib import Path

from PIL import Image

from chartlens import prompts
from chartlens.model.parsing import KeywordError, read_keywords
from chartlens.pipelines.calls import ask_model, count_calls
from chartlens.schema import Sample
from chartlens.toolkit import ToolNotFound


class FixedPipeline:
    name = "D"

    def __init__(self, model, toolkit, artifact_dir: str | Path | None = None, settings: dict | None = None):
        """`toolkit`: module or object with the functions listed in chartlens.toolkit.
        `settings`: the `vision` section of the run config, passed to `read_text`."""
        self.model = model
        self.tools = toolkit
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        self.ocr_options = {} if settings is None else {"settings": settings}

    def __call__(self, sample: Sample) -> dict:
        image = sample.load_image()
        events = []
        trace = {"events": events, "keywords": None}
        raw, failure = ask_model(self.model, image, prompts.KEYWORDS.format(question=sample.question), events)
        if failure is None:
            try:
                trace["keywords"] = read_keywords(raw)
            except KeywordError as e:
                failure = {"stop_reason": e.reason, "error": str(e)}
        outcome = failure or self._read_value(image, sample.qid, trace)
        return {"raw_output": raw, "trace": trace, **count_calls(events), **outcome}

    def _read_value(self, image, qid: str, trace: dict) -> dict:
        keywords = trace["keywords"]
        try:
            ocr = self._run(trace, "read_text", image, **self.ocr_options)
            trace["ocr"] = _jsonable(ocr)

            trace["bar_colors"] = _bar_colors(ocr)
            trace["keywords_swapped"] = _swapped(keywords, ocr, trace["bar_colors"])
            if trace["keywords_swapped"]:  # trace["keywords"] keeps the reply of the model
                keywords = {"series": keywords["category"], "category": keywords["series"]}
            color = None
            if keywords["series"] is not None and trace["bar_colors"] != 1:
                color = self._run(trace, "get_color", image, ocr, keywords["series"],
                                  params={"series": keywords["series"]})
            trace["color"] = _jsonable(color)

            bar = self._run(trace, "locate_bar", image, ocr, keywords["category"], color,
                            params={"category": keywords["category"], "color": trace["color"]})
            trace["bar"] = _jsonable(bar)
            trace["bar_image"] = self._save(getattr(bar, "annotated", None), qid)

            label = self._run(trace, "read_value_label", image, ocr, bar, check=_check_label)
            trace["label"] = _jsonable(label)
            if label["status"] == "success":
                trace["value_source"] = "label"
                value = label["value"]
            else:
                trace["value_source"] = "axis"
                trace["measure_reason"] = f"label_{label['status']}"
                value = self._run(trace, "measure_value", image, ocr, bar, check=_check_number)
        except _StepFailed as e:
            return {"stop_reason": e.stop_reason, "error": e.error}
        return {"prediction": float(value), "stop_reason": "answered"}

    def _run(self, trace: dict, step: str, *args, params=None, check=None, **kwargs):
        """Run one tool and log it with `params`. `check` raises ValueError on an invalid result."""
        event = {"type": "tool", "name": step, "executed": True, "params": params or {}}
        trace["events"].append(event)
        try:
            result = getattr(self.tools, step)(*args, **kwargs)
            if check:
                check(result)
        except Exception as e:
            kind = ("not_found" if isinstance(e, ToolNotFound) else
                    "not_implemented" if isinstance(e, NotImplementedError) else "tool_error")
            error = str(e) if kind == "not_found" else repr(e)
            event.update(status=kind, error=error)
            if getattr(e, "boxes", None):
                event["boxes"] = _jsonable(e.boxes)  # candidate regions for error analysis
            raise _StepFailed(f"{kind}:{step}", error) from e
        event["status"] = "ok"
        return result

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


class _StepFailed(Exception):
    def __init__(self, stop_reason: str, error: str):
        super().__init__(stop_reason)
        self.stop_reason = stop_reason
        self.error = error


def _bar_colors(ocr) -> int | None:
    """Number of distinct bar colors found by `read_text`, None if it reports no layout."""
    layout = getattr(ocr, "layout", None)
    if layout is None:
        return None
    colors = []
    for bar in layout.bars:
        if all(math.dist(bar.color, c) > ocr.settings["color_distance"] for c in colors):
            colors.append(bar.color)
    return len(colors)


def _swapped(keywords: dict, ocr, bar_colors: int | None) -> bool:
    """True if the series is an axis label and the category is not. With several bar colors
    the category must also be in the legend. Anything less clear is left to fail as it is."""
    if keywords["series"] is None:
        return False
    series, category = _plain(keywords["series"]), _plain(keywords["category"])
    axis, legend = ([_plain(row["text"]) for row in ocr if row.get("role") == role]
                    for role in ("category", "legend"))
    # The toolkit also accepts "Tháng 1" for the label "Doanh số tháng 1".
    if axis.count(series) != 1 or any(f" {text}".endswith(f" {category}") for text in axis):
        return False
    return bar_colors == 1 or legend.count(category) == 1


def _plain(text) -> str:
    """Lower case without Vietnamese marks, which OCR often misses."""
    text = unicodedata.normalize("NFD", str(text).casefold().replace("đ", "d"))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def _check_number(value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")


def _check_label(label) -> None:
    status = label.get("status") if isinstance(label, dict) else None
    if status not in ("success", "missing", "ambiguous"):
        raise ValueError(f"unexpected label result {label!r}")
    if status == "success":
        _check_number(label.get("value"))
