"""Inspect one chart with explicit keywords, without loading a model or answers."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from chartlens.config import load_config
from chartlens.toolkit import ToolNotFound

from . import get_color, locate_bar, measure_value, read_text, read_value_label


def inspect(image, category, series, settings):
    trace = {"category": category, "series": series}
    marked = image.convert("RGB")
    step = "read_text"
    try:
        rows = read_text(image, settings=settings)
        trace["ocr"] = list(rows)
        step = "get_color"
        color = get_color(image, rows, series) if series else None
        trace["color"] = color
        step = "locate_bar"
        bar = locate_bar(image, rows, category, color)
        marked = bar.annotated
        trace["bar"] = bar.to_dict()
        step = "read_value_label"
        label = read_value_label(image, rows, bar)
        trace["label"] = label
        if label["status"] == "success":
            result = label["value"]
        else:
            step = "measure_value"
            result = measure_value(image, rows, bar)
        trace.update(status="ok", source=step, prediction=result)
    except ToolNotFound as error:
        trace.update(status="failed", step=step, error=str(error), prediction=None)
        boxes = getattr(error, "boxes", [])
        if step == "measure_value":
            boxes = [r["box"] for r in rows if r["role"] == "tick"]
        trace["review_boxes"] = boxes
        draw = ImageDraw.Draw(marked)
        for box in boxes:
            draw.rectangle(box, outline="#d90041", width=3)
    return trace, marked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--category", required=True)
    parser.add_argument("--series")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        trace, marked = inspect(image, args.category, args.series, load_config(args.config)["vision"])
    args.output.mkdir(parents=True, exist_ok=True)
    marked.save(args.output / "marked.png")
    (args.output / "trace.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print({k: v for k, v in trace.items() if k != "ocr"})
    return int(trace["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
