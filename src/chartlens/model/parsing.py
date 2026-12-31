"""Turn raw Qwen text into structured answers."""

from __future__ import annotations

import json
import math
import re

from chartlens.tv1.answers import TOKEN, number


def parse_number(text: str | None) -> float | None:
    """Numeric answer from model output.

    Uses the last number in the reply (models that explain tend to end with the
    answer). Separators follow the scorer's rule: "6,2" is 6.2, "1.234,5" and
    "1,234.5" are 1234.5, and the ambiguous "1,234" / "1.234" are read with a
    decimal dot. Returns None if no valid number is found.
    """
    if not text:
        return None
    tokens = TOKEN.findall(text.replace("−", "-"))
    value = number(tokens[-1]) if tokens else None
    return float(value) if value is not None else None


class KeywordError(ValueError):
    """Invalid keyword reply. `reason` separates JSON syntax from field/type errors."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def read_keywords(text: str | None) -> dict:
    """Parse D's keyword JSON: {"series": str|None, "category": str}. Raises KeywordError."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise KeywordError("keyword_json_invalid", "no JSON object in the reply")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise KeywordError("keyword_json_invalid", str(e)) from e
    missing = [k for k in ("series", "category") if k not in data]
    if missing:
        raise KeywordError("keyword_schema_invalid", f"missing field: {', '.join(missing)}")
    for key in ("series", "category"):
        value = data[key]
        if value is None and key == "series":
            continue
        if (isinstance(value, bool) or not isinstance(value, (str, int, float))
                or (isinstance(value, float) and not math.isfinite(value))):
            raise KeywordError("keyword_schema_invalid", f"invalid {key}: {value!r}")
    category = str(data["category"]).strip()
    if not category:
        raise KeywordError("keyword_schema_invalid", "empty category")
    series = data["series"]
    series = None if series is None else str(series).strip()
    return {"series": None if series in ("", "null") else series, "category": category}
