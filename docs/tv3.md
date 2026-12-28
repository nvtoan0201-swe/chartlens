# TV3 · Shared bar-chart tools

## Run locally

Install the Tesseract executable with Vietnamese and English language data.
Check that `tesseract --list-langs` includes both `vie` and `eng`. From the
repository root, install the CPU dependencies and point the inspector at
one image with a **known** category and optional series.

```bash
python -m pip install -e ".[dev]"
python -m chartlens.tv1.hub --split dev
# Set DEV to the printed dev directory. Examples below use a POSIX shell.
python -m chartlens.tools "$DEV/images/dev-1-1.png" --category "Tháng 3" --series "Làm đẹp" --output ../review/grouped
python -m chartlens.tools "$DEV/images/dev-5-44.png" --category "Quý 3" --output ../review/single
```

Replace paths and keywords for the selected dev release. The inspector writes
`trace.json` and `marked.png`. Green identifies the category, orange the bar
and red the value edge. On lookup failure, review boxes mark candidates.
Exit code 1 means a tool could not find the target. A missing OCR engine or
invalid configuration is an execution error. No model or answer file is used.

## Call contract for TV2 and TV4

```python
from chartlens import tools as vision

tools = vision.with_settings(cfg["vision"])
ocr = tools.read_text(image)
color = tools.get_color(image, ocr, series) if series is not None else None
bar = tools.locate_bar(image, ocr, category, color)
label = tools.read_value_label(image, ocr, bar)
if label["status"] == "success":
    value = label["value"]  # zero is valid
elif label["status"] in ("missing", "ambiguous"):
    value = tools.measure_value(image, ocr, bar)
else:
    raise ValueError("Unexpected label status")
```

- **Images and coordinates.** Use PIL RGB, top-left origin and pixel boundaries
  `(left, top, right, bottom)`. For a transformed view containing the complete
  plot, call `tools.read_text(view.image, to_original=view.to_original)`.
  Use the original image afterwards. Applying the transform a second time
  moves the boxes. A tight crop without axes cannot calibrate a chart.
- **OCR.** The returned list contains raw `text`, `box`, `confidence` on the
  Tesseract scale and `role` (legend, category, tick, candidate or other).
  Keep the live object for later calls. Its layout and settings are attached
  in memory. A JSON trace is for inspection only. Legend entries include
  a swatch box and RGB. A missing or ambiguous match raises `ToolNotFound`.
- **Geometry.** `get_color` returns RGB. `locate_bar` selects one group, then
  one matching rectangle. A grouped chart requires a color. The returned
  `Bar` exposes `box`, `orientation`, `edge`, `annotated` and `to_dict()`.
  The serialized description omits the PIL image. Use the edge opposite
  the shared baseline even when it lies below or to the left of zero.
- **Values.** Printed labels must lie near the selected endpoint and inside
  the bar's cross-axis span. The result is a status dictionary. Only
  `success` includes a value. Low confidence and competing candidates
  yield `ambiguous`. Interpolation uses the two most widely separated ticks
  among equally supported pairs. At least two ticks and 75% agreement are
  required. Missing anchors or an inconsistent scale raise `ToolNotFound`.
- **Diagnostics.** Record the invoked step and error message. For a failed
  lookup, `getattr(error, "boxes", [])` supplies regions for review. Record
  executed calls including failures. Invalid requests remain separate.

The pipeline registry binds the vision settings to a separate toolkit for each
D run. TV4 should call the same factory above when constructing B. Do not
construct an OCR object by copying a serialized trace. The factory snapshots
the thresholds, including CLI overrides, without changing module state.
Third-party toolkits without this optional factory keep their original API.

Current D uses `legend_color` and `find_bar`, aliases for the same functions.
It currently measures directly. TV2 owns the change to check the label first
and record the source of the result. Without an explicit settings argument
the module reads `configs/default.yaml` from the repository root. Pass the
frozen vision mapping explicitly when integrating a custom configuration.
TV4 can expose the five functions to B and keep C limited to crop and zoom.
The inspector illustrates the fixed route, not an agent implementation.

## Validation and scope

Run `python -m pip install -e ".[dev]"` and `python -m pytest -q`.
Unit fixtures exercise layout, negative bars, ambiguous labels, numeric
zero, nonzero axis origins, missing ticks, original coordinates and D's
existing aliases. For a separate OCR check, inspect each dev chart using
known keywords, then compare with its dev cell outside the tool process.
Repeat with model-generated keywords to diagnose selection errors.

### R3 regression checks

Compare with dev references outside the inference process. The following
checks use supplied keywords. They isolate tool behavior from model selection.

| Case | What to verify |
| --- | --- |
| dev-1-1 | Four actual legend entries. Title glyphs never supply a swatch. |
| dev-1-1000 | Select “Tìm kiếm tự nhiên” with “Tháng 1” as an additional lookup on the same chart. The published question targets another cell. |
| dev-3-1567 and dev-1-1001 | “Máy tính để bàn” is one category. Keep both OCR boxes in `lines`. |
| dev-3-1571 | Merge “Nhà cửa và” with “vườn”, excluding the axis title. |
| dev-4-1855 | “Tháng 1” and “Doanh số tháng 1” select the same bar. Multiple matching periods must raise an error. |
| dev-5-44 | The printed label takes precedence in the inspector. The independent axis measurement remains available for diagnostics. |

Use the settings in [default.yaml](../configs/default.yaml) for the six
target types. Freeze them on dev. These tools assume a light background,
two visible plot spines, at least two solid colored bars, an aligned legend
and linear ticks. Grayscale, stacked or overlapping bars, rotated or deeply wrapped
labels, tiny bars and truncated views can fail. A zero-height bar may have
no detectable pixels. Missing geometry must not be treated as a numeric zero.

## Methods draft for the paper

We segment filled bar rectangles and legend swatches using RGB channel
spread and connected components. A candidate swatch must match the color
of a plotted bar. We join two nearby, aligned lines only within a single
category group and retain their separate OCR boxes. After exact matching,
a shortened period label may identify a unique full period suffix.
A shared endpoint determines the baseline
and orientation. We remove the colored regions and axis strokes from an
OCR copy and batch text crops for recognition with Tesseract. Text
normalization preserves the original OCR output for analysis. We identify
the category from its position along the categorical axis and select the
bar whose RGB color matches the legend entry. For annotated charts, the
label reader considers only high-confidence numbers adjacent to the
selected endpoint. The measurement tool estimates the linear mapping
from pixel positions to values using consistent axis ticks. Given two
anchors (p1, v1) and (p2, v2), it computes
`v = v1 + (p - p1) * (v2 - v1) / (p2 - p1)`. This handles reversed
pixel coordinates on vertical axes without assuming the first tick is zero.
