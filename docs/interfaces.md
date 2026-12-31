# V7 integration guide

See pages 3–6 of the [team plan](LM05-Phan-cong-V7.pdf) for each role's
handoff and acceptance checks. The table distinguishes the interfaces
in this checkout from the team's targets for integration.

| Area | Current implementation | V7 target and owners |
| --- | --- | --- |
| Input | [Loader](../src/chartlens/schema.py) reads `qid` and filters by `split` when requested. | TV1 supplies separate packages. TV2 coordinates mapping `id` and selecting a package with TV1. |
| Tool calls | [D](../src/chartlens/pipelines/fixed.py) uses `get_color`, `locate_bar`, `read_value_label`, then `measure_value` if the label is missing or ambiguous. | TV4 uses the same tools for B. |
| Prediction records | [Runner](../src/chartlens/runner.py) writes the V7 fields next to `qid`, `latency_s` and `num_*_calls`. | TV4 returns `num_*_calls` and `trace`. The runner adds the V7 names. |

## TV1 data

For V7, deliver a separate `questions.jsonl` and `images/` for each split.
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
Use the [current input example](../data/example_questions.jsonl) when testing
the existing loader. A V7 row alone lacks its required `qid` field.

## TV2 handoff

TV2 owns the model integration and configurations A and D. Start with
[V7 page 4](LM05-Phan-cong-V7.pdf#page=4) and check the evaluation and
logging rules on pages 7–9. Coordinate the following on dev.

- With TV1, verify that a Vietnamese answer such as `6,2` scores as `6.2`.
  Agree on how to handle ambiguous separators, units and missing predictions.
- With TV3, check that D accepts a reliable printed zero, interpolates only for
  missing or ambiguous labels, and records execution failures separately.
- With TV4, test one image followed by a two-image request. Compare recorded
  model and tool calls with the trace, including failed calls.

Use `load_model(cfg)` from [chartlens.model](../src/chartlens/model/__init__.py).
Use `model.ask(image, prompt)` for a single image and `model.chat(messages)`
for multiple images or turns. Both return raw text. Supply images in message
order and retain the raw response. See the [calling example](../README.md#integration).
Start a fresh history for every question and configuration.

For D, request a JSON object with two fields.

```json
{"series": "Malaysia", "category": "2016"}
```

Use a nonempty series name or JSON `null` for no legend. A category can be a
nonempty string or a finite number. When
[parsing](../src/chartlens/model/parsing.py) fails, D stops with
`keyword_json_invalid` for syntax errors or `keyword_schema_invalid` for
missing fields and wrong types.

## TV3 → B and D

Both B and D use the shared [toolkit](../src/chartlens/toolkit.py)
and the same vision settings, including CLI overrides.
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

For a vertical chart use the y coordinate of
the value edge. For a horizontal chart use x. Preserve the sign of negative bars.

| Proposed label result | Expected V7 action in D |
| --- | --- |
| `{"status": "success", "value": 6.2}` | Return the finite number, including zero. |
| `{"status": "missing"}` | Call `measure_value`. |
| `{"status": "ambiguous"}` | Call `measure_value`. |
| Execution error or invalid result | Stop with a failure. Raise `ToolNotFound` for a required target that cannot be located, such as a missing axis tick. |

D calls `get_color` only if the bars have more than one color. On single-series
charts it passes `None`, even if the model names a series.

D swaps the two keywords if the series is an axis label and the category is not.
With several bar colors the category must also be in the legend. The trace records
this in `keywords_swapped`, and `keywords` keeps the original reply.

If the category is still not an axis label, D uses the axis label named in the
question, but only if exactly one is named. The trace records it in
`category_from_question`.

Record the label status, the source of the final value and the reason for
interpolation. Count each tool that ran and failed once. Keep rejected
requests separate from executed calls.

## TV4 agent behavior

B and C share a loop, base instructions, turn limit, time budget and retry
rules. Adjust only the allowed tools and corresponding instructions. Enforce
C's crop/zoom restriction in code. Both can answer without calling a tool.

Validate JSON, action, image ID, argument types and bounds before executing.
Return the actual result, marked image or error to the next turn. Record
each raw reply, validation outcome, parameters, execution flag and result.
Count repair turns. Accept a valid answer on the final turn. On exhaustion
without an answer, record a null prediction and the stop reason.

### Configuration C checks

- **Coordinates for TV3.** Use `View.to_original(x, y)` from
  [views.py](../src/chartlens/views.py) on each corner of a box. A view's
  origin already includes all parent crops and its scale includes all zooms.
  Keep fractional coordinates until a pixel operation needs integers. Keep
  right and bottom edges exclusive. For example, after a crop at (100, 50)
  and a 2x zoom, crop again at (30, 10). The new origin is (115, 55) and
  (10, 10) maps to (120, 60). The offline test `test_mapping_to_original`
  reproduces this example.
- **Tools for TV2 and TV3.** B uses the five functions defined by
  [TV3](tv3.md) and the [model command format](../README.md#tv3-requests-in-b).
  D uses the same functions in a fixed order and checks the printed label first.
  C rejects all five specialized tools, even when a toolkit is installed.
- **Counts for TV1.** Count one model call per entry in `trace.turns`.
  Only a nested `tool` object with `executed: true` counts as a tool call.
  For example, a crop, a rejected OCR request, a zoom and an answer give
  four model calls and two tool calls. A timeout before a model reply
  still has a turn if the request started. Check failed executions separately
  from rejected requests with [the error summary](../README.md#check-agent-errors-offline).
- **Pre-model input failure.** If a sample image cannot be loaded, B/C record
  `input_error`, the error, `trace.stage = "load_image"`, no turns and zero calls.
  Keep the row. TV1 currently flags all empty traces, including this case.
  Coordinate strict scoring with TV1. Never add a fictitious model turn.
- **Resume for TV2.** Only the B/C CLI checks run ownership before `start_run`.
  The shared runner signature and predictions schema are unchanged. Direct
  callers of the runner must still use distinct run directories.

## Pipelines → TV1

V7 needs one row per `(id, config)` in `predictions.jsonl`. Compare the
[current output example](../README.md#outputs) with the target below.
The status strings shown here are proposed conventions.

| V7 fields | Meaning |
| --- | --- |
| `dataset`, `id`, `config` | Dataset name, string question ID and configuration letter. |
| `prediction`, `status`, `stop_reason` | Finite number and `ok`, or JSON `null` and `failed`, with a specific reason. An `ok` prediction still needs scoring. |
| `latency_ms` | Wall time in milliseconds including remote queueing and network time. |
| `model_calls`, `tool_calls` | Logical model turns and executed tool calls. |
| `trace` | Configuration-specific evidence used for error analysis. |

The current pipelines use [RECORD_DEFAULTS](../src/chartlens/schema.py).
The runner copies `qid` to `id`, converts `latency_s` to milliseconds and
maps the call counts, so pipelines must not set the V7 names themselves.
Let `chartlens.model.remote.ServerUnavailable` propagate from every pipeline.
The runner then stops without a record, and the question is run on resume.
A and D log every call in `trace.events`, which TV1's call audit reads.
Use TV1's evaluation metadata to group scores by chart type and table.
