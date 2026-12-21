"""Turn raw Qwen text into structured answers."""

from __future__ import annotations

import json
import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|-?\.\d+")


def parse_number(text: str | None) -> float | None:
    """Numeric answer from model output.

    Uses the whole reply if it is a number, otherwise the last number in it
    (models that explain tend to end with the answer). Handles thousands
    separators, %, unicode minus. Returns None if no number is found.
    """
    if not text:
        return None
    text = text.replace("−", "-").strip().rstrip(".%").strip()
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    token = text if _NUMBER.fullmatch(text) else matches[-1]
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def parse_keywords(text: str | None) -> dict | None:
    """Parse D's keyword JSON: {"series": str|None, "category": str}. None if invalid."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    category = data.get("category")
    if not isinstance(category, (str, int, float)) or str(category).strip() == "":
        return None
    series = data.get("series")
    series = str(series).strip() if series not in (None, "", "null") else None
    return {"series": series, "category": str(category).strip()}
