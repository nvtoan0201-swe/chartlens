"""Batch OCR of text regions. Coordinates always refer to the input image."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytesseract

from chartlens.config import load_config
from chartlens.toolkit import ToolNotFound

from .layout import Layout, Patch, segment


class Observations(list):
    """Serializable text rows plus geometry retained for subsequent tool calls."""

    def __init__(self, layout, settings):
        super().__init__()
        self.layout = layout
        self.settings = settings


def _regions(gray, layout, cfg):
    height, width = gray.shape
    ink = (gray < cfg["text_dark"]).astype(np.uint8)
    # Join words on one line without joining adjacent numbers or legend entries.
    gap = max(5, round(min(width, height) * 0.018))
    joint = cv2.dilate(ink, np.ones((max(2, gap // 3), gap), np.uint8))
    regions = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(joint)[2].tolist()[1:]:
        if h < gap * 0.65 or h > gap * 3.2:
            continue
        yy, xx = np.nonzero(ink[y:y+h, x:x+w])
        l, r = x + int(xx.min()), x + int(xx.max()) + 1
        t, b = y + int(yy.min()), y + int(yy.max()) + 1
        if b - t < gap * 0.6:
            continue
        mid = (t + b) / 2
        swatch = next((s for s in layout.swatches
                        if 0 <= l - s.box[2] <= gap * 2.5
                        and abs(mid - (s.box[1]+s.box[3])/2) < gap), None)
        if swatch:
            role = "legend"
        elif 0 < layout.left - r < gap * 2.5 and mid < layout.bottom + gap:
            role = "tick" if layout.vertical else "category"
        elif 0 < t - layout.bottom < gap * 2 and (l + r) / 2 >= layout.left - gap:
            role = "category" if layout.vertical else "tick"
        elif l >= layout.left and layout.top - gap <= mid <= layout.bottom + gap:
            role = "candidate"
        else:
            role = "other"
        regions.append((role, (l, t, r, b), swatch))
    return regions


def _recognize(gray, regions, cfg, numeric):
    if not regions:
        return
    scale = cfg["ocr_scale"]
    stride = max(b - t for _, (_, t, _, b), _ in regions) + 24
    width = max(r - l for _, (l, _, r, _), _ in regions) + 32
    page = np.full((len(regions) * stride, width), 255, np.uint8)
    for i, (_, (l, t, r, b), _) in enumerate(regions):
        y = i * stride + (stride - b + t) // 2
        page[y:y + b - t, 16:16 + r - l] = gray[t:b, l:r]
    page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    config = "--psm 6"
    if numeric:
        config += " -c tessedit_char_whitelist=0123456789.,-%"
    data = pytesseract.image_to_data(
        page, lang="eng" if numeric else cfg["languages"], config=config,
        output_type=pytesseract.Output.DICT, timeout=cfg["timeout_s"],
    )
    lines = [[] for _ in regions]
    for i, text in enumerate(data["text"]):
        if text.strip():
            pos = int((data["top"][i] + data["height"][i] / 2) / (stride * scale))
            lines[pos].append((text.strip(), float(data["conf"][i])))
    for words, (role, box, patch) in zip(lines, regions, strict=True):
        if not words:
            continue
        text = (" " if not numeric else "").join(w for w, _ in words)
        row = dict(text=text, box=box, confidence=min(v for _, v in words), role=role)
        if patch:
            row["swatch"] = patch.box
            row["color"] = patch.color
        yield row


def _join_categories(rows):
    """Join adjacent lines of a single tick, keeping the original OCR evidence."""
    layout, cfg = rows.layout, rows.settings
    axis = int(not layout.vertical)
    spans = [(g[0].box[axis], g[-1].box[axis + 2]) for g in layout.groups()]

    def group(box):
        center = (box[axis] + box[axis + 2]) / 2
        return next((i for i, (start, end) in enumerate(spans) if start <= center <= end), None)

    # Vertical charts center lines below the same group. Horizontal charts
    # right-align them to the left of the same group. Do not absorb axis titles.
    ordered = sorted(rows, key=lambda row: row["box"][1])
    removed = set()
    for i, first in enumerate(ordered):
        if i in removed or first["role"] != "category":
            continue
        l, t, r, b = first["box"]
        index = group(first["box"])
        if index is None:
            continue
        matches = []
        for j in range(i + 1, len(ordered)):
            second = ordered[j]
            if j in removed or second["role"] != ("other" if layout.vertical else "category"):
                continue
            x, y, right, bottom = second["box"]
            height = min(b - t, bottom - y)
            if not 0 <= y - b <= cfg["wrap_gap_heights"] * height:
                continue
            offset = (l + r - x - right) / 2 if layout.vertical else r - right
            if abs(offset) <= cfg["wrap_alignment_heights"] * height and group(second["box"]) == index:
                matches.append(j)
        if len(matches) != 1:
            continue
        j = matches[0]
        second = ordered[j]
        x, _, right, bottom = second["box"]
        first["lines"] = [dict(first), dict(second)]
        first["text"] += " " + second["text"]
        first["box"] = (min(l, x), t, max(r, right), bottom)
        first["confidence"] = min(first["confidence"], second["confidence"])
        removed.add(j)
    if removed:
        rows[:] = [row for i, row in enumerate(ordered) if i not in removed]


def _to_original(rows, transform):
    """Apply TV4's view transform once, including all cached geometry."""
    def box(bounds):
        l, t, r, b = bounds
        return tuple(round(v) for v in (*transform(l, t), *transform(r, b)))

    def patches(items):
        return [Patch(box(p.box), p.color) for p in items]

    for row in rows:
        row["box"] = box(row["box"])
        for line in row.get("lines", ()):
            line["box"] = box(line["box"])
        if "swatch" in row:
            row["swatch"] = box(row["swatch"])
    old = rows.layout
    left, top = transform(old.left, old.top)
    _, bottom = transform(old.left, old.bottom)
    baseline = transform(old.baseline, old.baseline)[int(old.vertical)]
    rows.layout = Layout(old.vertical, round(baseline), round(left), round(top), round(bottom),
                         patches(old.bars), patches(old.swatches))


def read_text(image, *, settings=None, to_original=None):
    """Read an original chart. Pass the vision mapping of the frozen run if available."""
    if settings is None:
        settings = load_config(Path("configs/default.yaml"))["vision"]
    layout, gray = segment(image, settings)
    regions = _regions(gray, layout, settings)
    rows = Observations(layout, settings)
    for numeric in (False, True):
        group = [r for r in regions if (r[0] in ("tick", "candidate")) == numeric]
        rows.extend(_recognize(gray, group, settings, numeric))
    if not rows:
        raise ToolNotFound("ocr: no readable text")
    _join_categories(rows)
    if to_original is not None:
        _to_original(rows, to_original)
    return rows
