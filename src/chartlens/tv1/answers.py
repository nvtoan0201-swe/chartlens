"""Read an explicit final quantity without consulting the expected answer."""

from decimal import Decimal, InvalidOperation
import math
import re
import unicodedata

# One token, including grouped thousands and exponent notation. Validate
# separators separately with the source's declared decimal convention.
TOKEN = re.compile(r"[+-]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?")
FINAL = re.compile(r"\b(?:đáp án|kết quả(?: cuối cùng)?|(?:final )?answer|là|is)\b\s*[:=]?\s*$")
SCALES = {"nghìn tỷ": 12, "tỷ": 9, "triệu": 6, "nghìn": 3}
ALIASES = {
    "phần trăm": "%", "percent": "%", "per cent": "%", "pct": "%",
    "tỷ lệ": "ratio", "dạng tỷ lệ": "ratio",
    "đô la mỹ": "usd", "$": "usd", "độ c": "°c", "độ celsius": "°c",
}


def number(raw, decimal_mark="."):
    """Accept one finite number in question units. Never infer scale from gold."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip().replace("−", "-").removesuffix("%").strip()
        if decimal_mark not in (".", ","):
            raise ValueError("Expected a dot or comma decimal separator")
        for mark in (decimal_mark, "," if decimal_mark == "." else "."):
            group = "," if mark == "." else "."
            sep = re.escape(group)
            point = re.escape(mark)
            integer = rf"(?:[1-9]\d{{0,2}}(?:{sep}\d{{3}})+|\d+)"
            if re.fullmatch(rf"[+-]?(?:{integer}(?:{point}\d+)?|{point}\d+)(?:[eE][+-]?\d+)?", text):
                raw = text.replace(group, "").replace(mark, ".")
                break
        else:
            return None
    try:
        result = Decimal(str(raw))
    except InvalidOperation:
        return None
    return result if result.is_finite() and math.isfinite(float(result)) else None


def _unit(text):
    name = " ".join(text.casefold().strip().split())
    name = re.sub(r"^ngàn\b", "nghìn", name)
    name = re.sub(r"\btỉ\b", "tỷ", name)
    return ALIASES.get(name, name)


def _scale(name):
    for prefix, power in SCALES.items():
        if name == prefix or name.startswith(prefix + " "):
            return _unit(name[len(prefix):]), power
    return name, 0


def _convert(value, source, target):
    if not source or source == target or (not target and source == "%"):
        return value
    if not target:
        return None
    if source == "ratio" and target == "%":
        return value.scaleb(2)
    base, power = _scale(source)
    expected, requested = _scale(target)
    if base == expected or (not base and power and expected not in ("%", "ratio")):
        return value.scaleb(power - requested)
    return None


def parse_answer(raw, unit="", decimal_mark="."):
    """Accept a bare value, a single quantity or a clearly marked final answer."""
    if not isinstance(raw, str):
        return number(raw, decimal_mark)
    text = unicodedata.normalize("NFC", raw).casefold().replace("−", "-")
    text = text.replace("**", "").strip().rstrip(".!").strip()
    text = re.sub(r"(?<!\w)([+-])\s+(?=\d)", r"\1", text)
    text = re.sub(r"\b(?:âm|minus)\s+(?=\d)", "-", text)
    if not text:
        return None
    # A scale label such as "8,5/10" contains a second digit sequence.
    scale = re.search(r"(?:\s+(?:điểm\s+)?(?:trên|thang)\s+|\s*/\s*)(10|100)$", text)
    if scale and _unit(unit) == "thang " + scale[1]:
        text = text[:scale.start()].strip()
    tokens = list(TOKEN.finditer(text))
    if not tokens:
        return None
    match = tokens[-1]
    before = text[:match.start()].rstrip()
    if len(tokens) > 1 and not FINAL.search(before):
        return None
    if before.endswith(("-", "+", "/", ".", ",")) or re.search(r"\b(?:nan|inf|infinity)\b", before):
        return None
    value = number(match[0], decimal_mark)
    if value is None:
        return None
    suffix = _unit(text[match.end():])
    if before.endswith("$") or re.search(r"\busd$", before):
        if suffix:
            return None
        suffix = "usd"
    if not suffix and re.search(r"\b(?:ratio|dạng tỷ lệ)\s*[:=]?$", before):
        suffix = "ratio"
    return _convert(value, suffix, _unit(unit))
