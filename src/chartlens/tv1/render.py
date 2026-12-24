"""Reproducible Matplotlib redraws from table values, independent of gold answers."""

from decimal import Decimal, ROUND_HALF_UP
from textwrap import fill

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

PALETTES = [
    ["#20699b", "#e67724", "#18967c", "#b34455", "#8159aa", "#c69b12", "#469ebc", "#725143"],
    ["#284c77", "#d4625d", "#2b9089", "#e2a229", "#9867ac", "#859c35", "#399bd4", "#885645"],
    ["#077c83", "#d97532", "#5b55a5", "#b85784", "#719f45", "#4776b2", "#c49921", "#824131"],
]
FONTS = ("DejaVu Sans", "DejaVu Serif")


def display(value, digits=None):
    if digits is not None:
        value = value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return format(value.normalize(), "f").replace(".", ",")


def render(chart, vi, path, style):
    palette = PALETTES[style % len(PALETTES)]
    font = FONTS[(style // 3) % 2]
    right = (style // 6) % 2 == 1
    horizontal = chart.kind.startswith("horizontal")
    printed = chart.kind.endswith("_wi_anno")
    count, n = len(chart.series), len(chart.categories)
    width = max(10.5, n * (0.62 + 0.15 * count)) if not horizontal else 10.5
    height = max(6.1, 2.1 + n * max(0.4, 0.13 * count)) if horizontal else 6.1
    legend_labels = [vi["display_key"]["vi"]] if vi.get("display_key") else vi["series"]
    if right and any(legend_labels):
        width += 2
    with mpl.rc_context({"font.family": font, "font.size": 11, "text.color": "#193143",
                         "axes.labelcolor": "#243d50", "xtick.color": "#344857",
                         "ytick.color": "#344857", "axes.unicode_minus": False}):
        fig = Figure(figsize=(width, height), dpi=120, layout="constrained")
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#96a9b7")
        ticks = np.arange(n)
        span = (0.78 if count > 1 else 0.57) / count
        annotations = []
        for j, row in enumerate(chart.values):
            pos = ticks + (j - (count - 1) / 2) * span
            color = palette[j % len(palette)]
            bars = (ax.barh if horizontal else ax.bar)(
                pos, [float(v) for v in row], span * 0.94, color=color,
                label=legend_labels[j])
            if printed:
                annotations.extend(ax.bar_label(bars, labels=[display(v) for v in row],
                                                padding=4, fontsize=11))
        if any(legend_labels):
            if right:
                ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
            else:
                ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncols=min(count, 4),
                          frameon=False, fontsize=10, columnspacing=1.15)
        fig.suptitle(fill(vi["title"], width=68), fontsize=16, fontweight="bold", y=None)
        if horizontal:
            ax.set_yticks(ticks, [fill(s, 22) for s in vi["categories"]])
            # Only unannotated test PNGs list the first category at the top.
            # Inverting the axis also preserves the order within each group.
            if chart.split == "test" and not printed:
                ax.invert_yaxis()
            ax.set_ylabel(vi["x_label"], labelpad=10)
            ax.set_xlabel(vi["y_label"], labelpad=9)
            ax.margins(x=0.16 if printed else 0.06)
        else:
            labels = [fill(s, 14, break_long_words=False) for s in vi["categories"]]
            angle = 35 if n >= 6 and max(map(len, labels)) > 8 else 0
            ax.set_xticks(ticks, labels, rotation=angle, ha="right" if angle else "center")
            ax.set_xlabel(vi["x_label"], labelpad=9)
            ax.set_ylabel(vi["y_label"], labelpad=10)
            ax.margins(y=0.15 if printed else 0.08)
        axis = ax.xaxis if horizontal else ax.yaxis
        formatter = FuncFormatter(lambda v, _: f"{v:.8f}".rstrip("0").rstrip(".").replace(".", ","))
        axis.set_major_formatter(formatter)
        axis.set_major_locator(MaxNLocator(7, min_n_ticks=4))
        axis.grid(color="#dce4eb", linewidth=0.8)
        ax.tick_params(length=3, pad=6)
        canvas.draw()
        renderer = canvas.get_renderer()
        issues = []
        for group in [ax.get_xticklabels(), ax.get_yticklabels(), annotations]:
            boxes = [t.get_window_extent(renderer) for t in group]
            if any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])):
                issues.append("overlap")
        for t in fig.findobj(mpl.text.Text):
            if t.get_visible() and t.get_text() and t.axes is not None and not t.get_text().startswith("_"):
                box = t.get_window_extent(renderer)
                if box.width and box.height and not fig.bbox.contains(*box.get_points()[0]):
                    issues.append("outside")
                if box.width and box.height and not fig.bbox.contains(*box.get_points()[1]):
                    issues.append("outside")
        fig.set_layout_engine(None)
        canvas.print_png(path)
        fig.clear()
    return {"font": font, "palette": style % 3,
            "legend": ("right" if right else "top") if any(legend_labels) else "none",
            "layout_flags": sorted(set(issues))}
