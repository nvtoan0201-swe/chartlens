# V7 integration guide

See pages 3–6 of the [team plan](LM05-Phan-cong-V7.pdf) for each role's
handoff and acceptance checks.

## TV1 → inference

Put `questions.jsonl` and `images/` under each of `data/dev/` and `data/test/`.
Use one UTF-8 JSON object per line with exactly these three fields.

```json
{"id": "demo-001", "image": "demo-001.png", "question": "Theo biểu đồ, doanh thu năm 2020 là bao nhiêu?"}
```

Use unique string IDs and preserve leading zeros. Resolve the image relative
to the selected split's image directory. Each file without a `split` field
belongs to one split only. See the [data layout](../data/README.md).

TV1 keeps `answers.jsonl` separate, with the answer, unit, `table_id`, chart
type, split and source reference for each ID. Keep these fields out of model
messages and tool selection. Only dev answers are available during development.
The [loader](../src/chartlens/schema.py) maps `id` to `Sample.qid` and also
accepts legacy rows with `qid` and `split`.

## TV2 → model callers

Use `load_model(cfg)` from [chartlens.model](../src/chartlens/model/__init__.py).
Use `model.ask(image, prompt)` for a single image and `model.chat(messages)`
for multiple images or turns. Both return raw text. Supply images in message
order and retain the raw response. See the [calling example](../README.md#integration).
Start a fresh history for every question and configuration.

For D, Qwen returns a JSON object with exactly two fields.

```json
{"series": "Malaysia", "category": "2016"}
```

Use a nonempty series name or JSON `null` for no legend. A category can be a
nonempty string or a finite number. The [parser](../src/chartlens/model/parsing.py)
converts it to text. D stops with `keyword_parse_failed` on failure. Check
`trace.validation` for `invalid_json` or `invalid_schema`.

## TV3 → B and D

Both callers use the same [toolkit](../src/chartlens/toolkit.py) and settings.
Use RGB PIL images. Express boxes as `(left, top, right, bottom)` in pixels
of the Vietnamese image, starting at the top left, with x right and y down.
Map a transformed view back exactly once. After a crop at `(100, 50)` and
2× zoom, view point `(40, 20)` maps to original point `(120, 60)`.

| Function | Expected result |
| --- | --- |
| `read_text(image)` | OCR regions with original text, box and confidence when available. |
| `get_color(image, ocr, series)` | RGB tuple for the requested series in the legend. |
| `locate_bar(image, ocr, category, color)` | Bar box, orientation and value edge. Pass `None` for color on single-series charts. An optional `.annotated` image supports diagnosis. |
| `read_value_label(image, ocr, bar)` | A status dictionary as specified below. |
| `measure_value(image, ocr, bar)` | Finite numeric value interpolated from two reliable, distinct ticks on the same linear axis. |

The resolver also accepts the older names `legend_color` and `find_bar`.
Use the V7 names in new code. For a vertical chart use the y coordinate of
the value edge. For a horizontal chart use x. Preserve the sign of negative bars.

| Label result | Action in [D](../src/chartlens/pipelines/fixed.py) |
| --- | --- |
| `{"status": "success", "value": 6.2}` | Return the finite number, including zero. |
| `{"status": "missing"}` | Call `measure_value`. |
| `{"status": "ambiguous"}` | Call `measure_value`. |
| Execution error or invalid result | Stop with a failure. Raise `ToolNotFound` for a required target that cannot be located, such as a missing axis tick. |

D records `trace.steps`, `trace.label_status` and `trace.value_source` when
available. Count a tool that ran and failed once. Keep rejected requests
separate from executed calls.

## TV4 agent behavior

B and C share a loop, base instructions, turn limit, time budget and retry
rules. Adjust only the allowed tools and corresponding instructions. Enforce
C's crop/zoom restriction in code. Both can answer without calling a tool.

Validate JSON, action, image ID, argument types and bounds before executing.
Return the actual result, marked image or error to the next turn. Record
each raw reply, validation outcome, parameters, execution flag and result.
Count repair turns. Accept a valid answer on the final turn. On exhaustion
without an answer, record a null prediction and the stop reason.

## Pipelines → TV1

The [runner](../src/chartlens/runner.py) writes one JSONL row per `(id, config)`
in each run's `predictions.jsonl`. See a [complete example](../README.md#outputs).

| V7 fields | Meaning |
| --- | --- |
| `dataset`, `id`, `config` | Dataset name, string question ID and configuration letter. |
| `prediction`, `status`, `stop_reason` | Finite number and `ok`, or JSON `null` and `failed`, with a specific reason. An `ok` prediction still needs scoring. |
| `latency_ms` | Wall time in milliseconds including remote queueing and network time. |
| `model_calls`, `tool_calls` | Logical model turns and executed tool calls. |
| `trace` | Configuration-specific evidence used for error analysis. |

Pipeline authors return the internal keys in [RECORD_DEFAULTS](../src/chartlens/schema.py),
including `num_model_calls` and `num_tool_calls`. The runner adds the V7 names.
Legacy `qid`, `latency_s` and `num_*_calls` are aliases. Avoid counting them
twice. Use TV1's evaluation metadata to group scores by chart type and table.
