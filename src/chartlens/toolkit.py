"""What pipeline D expects from its toolkit module (configured as `toolkit` in the config).

The module must provide these functions, working on PIL RGB images in original-image
coordinates. On failure they raise `ToolNotFound("what was missing")` (imported from
here) instead of returning None; D records it as `not_found:<step>`.

    read_text(image) -> list                              OCR boxes for legend, labels, ticks
    get_color(image, ocr, series: str) -> (r, g, b)       legend color of the series
    locate_bar(image, ocr, category: str, color) -> bar   color is None for single-series charts;
                                                          bar may have `.annotated` (PIL image)
    read_value_label(image, ocr, bar) -> dict             {"status": "success", "value": 6.2}
                                                          or {"status": "missing" | "ambiguous"}
    measure_value(image, ocr, bar) -> float               value at the bar end from axis ticks

Return values are logged in D's trace: give them a `to_dict()` or make them dataclasses.
"""

from __future__ import annotations

import importlib

STEPS = ("read_text", "get_color", "locate_bar", "read_value_label", "measure_value")
_LEGACY = {"get_color": "legend_color", "locate_bar": "find_bar"}


def resolve_tool(toolkit, name: str):
    """Resolve V7 names while accepting the original color and bar functions."""
    func = getattr(toolkit, name, None)
    if func is None and name in _LEGACY:
        func = getattr(toolkit, _LEGACY[name], None)
    return func


class ToolNotFound(Exception):
    """A tool could not find what it was asked for (legend, bar, axis, ...)."""


def load_toolkit(module: str):
    try:
        toolkit = importlib.import_module(module)
    except ModuleNotFoundError as e:
        raise SystemExit(f"Pipeline D needs the toolkit module {module!r} : {e}") from e
    missing = [name for name in STEPS if not callable(resolve_tool(toolkit, name))]
    if missing:
        raise SystemExit(f"Toolkit {module!r} is missing: {', '.join(missing)}")
    return toolkit
