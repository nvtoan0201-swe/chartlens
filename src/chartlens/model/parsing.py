"""Turn raw Qwen text into structured answers."""

from __future__ import annotations

import json
import math
import re

_NUMBER = re.compile(r"[-+]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][-+]?\d+)?$")
_FINAL = re.compile(r"\b(?:answer|is|là|đáp án)\b\s*[:=]?\s*$", re.IGNORECASE)


def parse_number(text: str | None, *, decimal_mark: str = ".") -> float | None:
    """Parse a finite answer. Use the source decimal mark for ambiguous groups of three."""
    if decimal_mark not in (".", ","):
        raise ValueError("decimal_mark must be '.' or ','")
    if not text:
        return None
    text = text.replace("−", "-").strip().rstrip(".%").strip()
    match = _NUMBER.search(text)
    if not match:
        return None
    if match.start() and not _FINAL.search(text[:match.start()]):
        return None
    token, _, exponent = match.group().lower().partition("e")
    sign = "-" if token.startswith("-") else ""
    token = token.lstrip("+-")
    # Try the declared convention first. Only switch when its grouping is impossible.
    other = "," if decimal_mark == "." else "."
    for decimal, group in ((decimal_mark, other), (other, decimal_mark)):
        integer, _, fraction = token.partition(decimal)
        if fraction and not fraction.isdigit():
            continue
        if group in integer and not re.fullmatch(r"[1-9]\d{0,2}(?:[.,]\d{3})+", integer):
            continue
        normalized = sign + integer.replace(group, "") + "." + fraction
        value = float(normalized + ("e" + exponent if exponent else ""))
        return value if math.isfinite(value) else None
    return None


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate field")
    return data


def validate_keywords(text: str | None) -> tuple[dict | None, str]:
    """Keep malformed JSON separate from invalid keyword fields for the error report."""
    raw = (text or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    try:
        data = json.loads(fence[1] if fence else raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not isinstance(data, dict) or set(data) != {"category", "series"}:
        return None, "invalid_schema"
    category, series = data["category"], data["series"]
    if type(category) not in (str, int, float) or not str(category).strip():
        return None, "invalid_schema"
    if isinstance(category, float) and not math.isfinite(category):
        return None, "invalid_schema"
    if series is not None and (not isinstance(series, str) or not series.strip()):
        return None, "invalid_schema"
    return {"series": series.strip() if series else None, "category": str(category).strip()}, "ok"


def parse_keywords(text: str | None) -> dict | None:
    return validate_keywords(text)[0]
