"""Shared bar-chart tools for B and D. Inputs and outputs use original pixels."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations
from types import SimpleNamespace

from PIL import Image, ImageDraw

from chartlens.toolkit import ToolNotFound

from .ocr import read_text


@dataclass
class Bar:
    box: tuple[int, int, int, int]
    orientation: str
    edge: int
    annotated: Image.Image = field(repr=False, compare=False)

    def to_dict(self):
        return dict(box=self.box, orientation=self.orientation, edge=self.edge)


def _key(text):
    text = str(text).strip().casefold().replace("đ", "d").replace("|", "i")
    text = "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(c))
    text = " ".join(text.split())
    # Keep letters in product names distinct; correct Roman numerals only in context.
    return re.sub(r"(?:(?<=\bquy )|(?<=\bhoc ky ))[il]{1,3}$", lambda m: "i" * len(m[0]), text)


def _lookup(ocr, role, name):
    key = _key(name)
    pool = [r for r in ocr if r["role"] == role]
    hits = [r for r in pool if _key(r["text"]) == key]
    # A question can refer to a period without the metric printed before it.
    # Require an entire period at the end, unique across all categories.
    if not hits and role == "category" and re.fullmatch(
            r"(?:thang|quy|nam|tuan|hoc ky) (?:[0-9]+|i{1,3}|iv)", key):
        hits = [r for r in pool if _key(r["text"]).endswith(" " + key)]
    # Allow one interior OCR letter error only in longer labels. Never
    # substitute digits, isolated letters, initials or category suffixes.
    if not hits and len(key) >= 7:
        for row in pool:
            other = _key(row["text"])
            if len(other) != len(key):
                continue
            diff = [i for i, (a, b) in enumerate(zip(key, other)) if a != b]
            if len(diff) == 1:
                i = diff[0]
                if (0 < i < len(key) - 1 and key[i-1:i+2].isalpha()
                        and other[i].isalpha()):
                    hits.append(row)
    if not key or len(hits) != 1:
        error = ToolNotFound(f"{role}: {len(hits)} matches for {name!r}")
        error.boxes = [r["box"] for r in ocr if r["role"] == role]
        raise error
    return hits[0]


def get_color(image, ocr, series):
    """Associate a legend entry with its adjacent RGB patch."""
    return tuple(_lookup(ocr, "legend", series)["color"])


def _center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def locate_bar(image, ocr, category, color=None):
    """Select the category group first, then the requested color inside it."""
    target = _lookup(ocr, "category", category)
    layout = ocr.layout
    axis = 0 if layout.vertical else 1
    position = _center(target["box"], axis)
    matches = []
    for group in layout.groups():
        start, end = group[0].box[axis], group[-1].box[axis + 2]
        if start <= position <= end:
            matches.append(group)
    if len(matches) != 1:
        raise ToolNotFound(f"group: cannot align category {category!r}")
    group = matches[0]
    if color is None and len(group) != 1:
        raise ToolNotFound("color: series required for grouped bars")
    selected = [p for p in group if color is None or
                math.dist(p.color, color) <= ocr.settings["color_distance"]]
    if len(selected) != 1:
        error = ToolNotFound(f"color: {len(selected)} matching bars in group")
        error.boxes = [p.box for p in group]
        raise error
    box = selected[0].box
    endpoints = box[1 - axis::2]
    edge = max(endpoints, key=lambda p: abs(p - layout.baseline))
    annotated = image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    draw.rectangle(target["box"], outline="#00815d", width=3)
    draw.rectangle(box, outline="#fa6500", width=4)
    l, t, r, b = box
    line = (l - 5, edge, r + 5, edge) if layout.vertical else (edge, t - 5, edge, b + 5)
    draw.line(line, fill="#d90041", width=4)
    return Bar(box, "vertical" if layout.vertical else "horizontal", edge, annotated)


# The current D registry imports these two names.
legend_color = get_color
find_bar = locate_bar


def _number(text):
    text = text.strip().replace("−", "-").removesuffix("%")
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:\.\d{3})+,\d+|\d+(?:[.,]\d+)?)", text):
        return None
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    value = float(text)
    return value if math.isfinite(value) else None


def read_value_label(image, ocr, bar):
    """Only consider labels centered on the bar and outside its value edge."""
    cfg = ocr.settings
    axis = 1 if bar.orientation == "vertical" else 0
    cross = 1 - axis
    l, r = bar.box[cross::2]
    high = bar.edge == bar.box[axis + 2]
    candidates = []
    for row in ocr:
        if row["role"] != "candidate":
            continue
        box = row["box"]
        height = max(1, box[3] - box[1])
        gap = (box[axis] - bar.edge if high else bar.edge - box[axis + 2]) / height
        if not (l <= _center(box, cross) <= r and 0 <= gap <= cfg["label_gap_heights"]):
            continue
        candidates.append((gap, row))
    if not candidates:
        return {"status": "missing"}
    candidates.sort(key=lambda pair: pair[0])
    gap, row = candidates[0]
    value = _number(row["text"])
    if (value is None or (row.get("confidence") or 0) < cfg["min_label_confidence"]
            or (len(candidates) > 1 and candidates[1][0] - gap <= cfg["ambiguity_heights"])):
        return {"status": "ambiguous"}
    return {"status": "success", "value": value}


def interpolate(p, p1, v1, p2, v2):
    """Interpolate on a linear axis, including negative and nonzero ranges."""
    if p1 == p2 or v1 == v2 or not all(math.isfinite(x) for x in (p, p1, v1, p2, v2)):
        raise ToolNotFound("axis: invalid anchors")
    value = v1 + (p - p1) * (v2 - v1) / (p2 - p1)
    if not math.isfinite(value):
        raise ToolNotFound("axis: invalid measurement")
    return value


def measure_value(image, ocr, bar):
    """Fit a majority of reliable ticks and interpolate using the widest inlier pair."""
    cfg = ocr.settings
    axis = 1 if bar.orientation == "vertical" else 0
    ticks = []
    for row in ocr:
        if row["role"] != "tick" or (row.get("confidence") or 0) < cfg["min_tick_confidence"]:
            continue
        value = _number(row["text"])
        if value is not None:
            ticks.append((_center(row["box"], axis), value))
    ticks.sort()
    best = None
    for (p1, v1), (p2, v2) in combinations(ticks, 2):
        if p2 <= p1 or (v1 <= v2 if axis == 1 else v1 >= v2):
            continue
        hits = sum(abs(p - interpolate(v, v1, p1, v2, p2)) <= cfg["tick_tolerance_px"]
                   for p, v in ticks)
        candidate = hits, p2 - p1, p1, v1, p2, v2
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None or best[0] < max(2, math.ceil(0.75 * len(ticks))):
        raise ToolNotFound("axis: insufficient consistent ticks")
    _, span, p1, v1, p2, v2 = best
    if max(p1 - bar.edge, bar.edge - p2) > cfg["max_extrapolation"] * span:
        raise ToolNotFound("axis: edge outside calibrated range")
    return interpolate(bar.edge, p1, v1, p2, v2)


def with_settings(settings):
    """Bind one run's vision settings without mutating the shared module."""
    return SimpleNamespace(
        read_text=partial(read_text, settings=dict(settings)),
        get_color=get_color, legend_color=legend_color,
        locate_bar=locate_bar, find_bar=find_bar,
        read_value_label=read_value_label, measure_value=measure_value,
    )
