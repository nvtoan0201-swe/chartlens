"""Locate solid bars, the common baseline and the left/bottom plot spines."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from chartlens.toolkit import ToolNotFound


@dataclass(frozen=True)
class Patch:
    box: tuple[int, int, int, int]
    color: tuple[int, int, int]


@dataclass
class Layout:
    vertical: bool
    baseline: int
    left: int
    top: int
    bottom: int
    bars: list[Patch]
    swatches: list[Patch]

    def groups(self):
        """Group rectangles along the categorical axis in pixel order."""
        axis = int(not self.vertical)
        groups = []
        for patch in self.bars:
            width = patch.box[axis + 2] - patch.box[axis]
            if not groups or patch.box[axis] - groups[-1][-1].box[axis + 2] > width * 0.4:
                groups.append([])
            groups[-1].append(patch)
        return groups


def segment(image, cfg):
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (np.ptp(rgb, axis=2) >= cfg["min_chroma"]).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(mask)[2]
    patches = []
    for x, y, w, h, area in stats.tolist()[1:]:
        if min(w, h) < cfg["min_component"] or area < cfg["min_fill"] * w * h:
            continue
        color = tuple(int(v) for v in rgb[y + h // 2, x + w // 2])
        patches.append(Patch((x, y, x + w, y + h), color))
        gray[y:y + h, x:x + w] = 255
    if not patches:
        raise ToolNotFound("bars: no solid colored rectangles")

    # Plot borders are long, dark runs. Swatches outside the plot can be
    # above, below or to the right of the axes.
    dark = (gray < cfg["axis_dark"]).astype(np.uint8)
    h, w = gray.shape

    def spine(vertical):
        k = max(3, (h if vertical else w) // 10)
        kernel = np.ones((k, 1) if vertical else (1, k), np.uint8)
        runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
        counts = runs.sum(axis=0 if vertical else 1)
        pos = int(counts.argmax())
        coords = np.flatnonzero(runs[:, pos] if vertical else runs[pos, :])
        if not len(coords):
            raise ToolNotFound("axes: missing plot border")
        return pos, int(coords.min()), int(coords.max())

    left, top, _ = spine(True)
    bottom, _, right = spine(False)
    candidates, swatches = [], []
    for patch in patches:
        l, t, r, b = patch.box
        if left <= (l + r) / 2 <= right and top <= (t + b) / 2 <= bottom:
            candidates.append(patch)
        else:
            swatches.append(patch)

    # Look for a common endpoint, allowing negative bars on the other side.
    best = []
    score = (0, False)
    for vertical in (True, False):
        axis = int(vertical)
        for patch in candidates:
            for edge in patch.box[axis::2]:
                group = [p for p in candidates if min(abs(v - edge) for v in p.box[axis::2]) <= 2]
                rank = (len(group), abs(edge - (bottom if vertical else left)) <= 2)
                if rank > score:
                    score = rank
                    best, direction, baseline = group, vertical, edge
    if len(best) < 2 or len(best) != len(candidates):
        raise ToolNotFound("bars: no reliable shared baseline")
    best.sort(key=lambda p: p.box[int(not direction)])
    # Glyph stems can also be solid colored rectangles. A swatch should
    # be square or wider and correspond to a color inside the plot.
    swatches = [
        s for s in swatches
        if s.box[2] - s.box[0] >= s.box[3] - s.box[1]
        and any(dist(s.color, p.color) <= cfg["color_distance"] for p in best)
    ]
    layout = Layout(direction, baseline, left, top, bottom, best, swatches)

    # Strip grid and spines including short tick strokes. Preserve text outside them.
    pad = max(2, round(min(h, w) * 0.011))
    gray[gray > cfg["axis_dark"]] = 255
    gray[top:bottom + 2, max(0, left - pad):left + 2] = 255
    gray[max(0, bottom - 1):bottom + pad + 1, max(0, left - 2):right + 1] = 255
    return layout, gray
