# ChartLens

LM05: Multimodal Agents for Visual Reasoning in Question Answering on Complex Charts.

Four configurations on ChartBench numeric questions (NQA), all using **Qwen2.5-VL-3B-Instruct**
served from one shared Colab T4:

- **A, direct answer.** The original image and the question go to Qwen, which returns a single number.
- **B, vision agent.** The same loop and limits as C, with five additional TV3 tools.
- **C, crop and zoom agent.** Qwen answers immediately or requests one image operation per turn.
  The agent validates the request and returns the actual image to Qwen. No OCR or D toolkit is needed.
- **D, fixed pipeline.** Qwen extracts keywords (series, category), then toolkit functions run in a fixed
  order: read text → legend color if needed → locate the bar → read its printed label.
  D measures along the axis only for a missing or ambiguous label.

The model runs only on the shared server (Colab T4, about 7 GB in fp16). Every run calls it
over HTTP, so the client needs no GPU.

## LM05 V7 team plan

The run instructions below describe the current implementation. The V7 plan
defines the work each team member will integrate.

- [Original V7 plan (Vietnamese PDF)](docs/LM05-Phan-cong-V7.pdf)
- [Course deliverables and team roles](docs/requirements.md#team-handoffs)
- [Current interfaces and V7 targets](docs/interfaces.md)
- [Experiment and scoring checklist](docs/experiment.md)

## Repository layout

```
configs/default.yaml               all settings (model, resolution, decoding, paths, server)
data/README.md                     input format for questions.jsonl
notebooks/chartlens_colab.ipynb    run A and D on Colab (calls the server)
scripts/deploy_colab_server.sh     start the shared model server (Colab CLI)
notebooks/chartlens_server.ipynb   start the shared model server (Colab UI)
src/chartlens/
  model/remote.py    RemoteQwenVL: client for the shared server (ask / chat)
  model/qwen.py      QwenVL: inference used inside the server
  model/parsing.py   number and keyword parsing
  prompts.py         prompts for A, B, C and D
  pipelines/         direct.py (A), agent.py (B/C), vision.py (B state), fixed.py (D), registry
  views.py           crop, zoom and coordinate transforms back to the input image
  toolkit.py         functions D expects from its toolkit module
  runner.py          run directory, logging, checkpoint/resume, summary
  run.py             CLI: run a configuration
  smoke.py           CLI: memory / image input / answer format check
  serve.py           CLI: model server
tests/
```

## How to run

### 1. Install

```bash
git clone https://github.com/nvtoan0201-swe/chartlens.git && cd chartlens
pip install -e ".[dev]"
pytest
```

### 2. Connect to the shared server

Use the URL and token printed when the server was started (see [Shared model server](#shared-model-server)):

```bash
export CHARTLENS_URL=https://xxxx.trycloudflare.com
export CHARTLENS_TOKEN=<token>
python -m chartlens.smoke        # expect: raw output '21', parsed 21.0
```

The client refuses to connect if the server's `model` settings differ from `configs/default.yaml`.

### 3. Put the data in place

For the [Vietnamese V7 release](https://huggingface.co/datasets/hanggio2105/chartlens-vi),
run sections 1 and 3 of the [Colab notebook](notebooks/chartlens_colab.ipynb)
to preview dev without a model server or Hugging Face login. For a local
download, run `python -m chartlens.tv1.hub --split dev` from this checkout.
Point the runner at `questions.runner.jsonl` and `images/` in the printed
directory. See the [TV1 guide](docs/tv1.md#use-the-shared-hugging-face-dataset)
for the Python loader and release details.

For the default local paths, use the following layout.

```
data/questions.jsonl
data/images/...
```

Or point to them anywhere with `--set data.questions=... data.image_root=...`.

For V7 R3, explicitly set both paths to the verified Hub split. Older local
inputs may have the same IDs but different images or questions. Use a fresh
run directory for each release and configuration.

### 4. Run on verified R3 dev inputs

Use the PowerShell example below for B and C. The same R3 input overrides
apply to A and D. Select a different run name for each configuration.

For A and D on Colab, open `notebooks/chartlens_colab.ipynb` (a CPU runtime is enough) and run the cells top to bottom.
Results are written to Google Drive.

To score saved dev predictions, use section 5.1 in Colab or run the following
from the project root. The evaluator downloads the 60 filtered dev labels
separately. Inference only loads images and questions.

```bash
python -m chartlens.tv1.evaluate --dev-from-hub --configs A --predictions runs/A_dev/predictions.jsonl --out results/A_dev.json
```

See [dev scoring](docs/tv1.md#score-dev-predictions) for the Python helper
and local file option. Test answers remain private.

### Environment of the A and D runs

| | Model server (Colab) | Client (OCR, runner) |
|---|---|---|
| Hardware | Tesla T4, 14.56 GB | CPU only |
| Python | 3.13.18 | 3.13.14 |
| Model | `Qwen/Qwen2.5-VL-3B-Instruct` at `66285546d2b821cf421d4f5eb2576359d3770cd3`, fp16, sdpa, no quantization | |
| Libraries | torch 2.14.1+cu130, transformers 4.57.6, accelerate 1.16.0 | Tesseract 5.5.0 (vie+eng), pytesseract 0.3.13, opencv-python-headless 5.1.0.95 |
| Shared | pillow 13.0.0, numpy 2.4.6 | pillow 13.0.0, numpy 2.6.0 |

Decoding is greedy and the seed is 42. Each run directory records the exact versions in
`env.json` (client) and `server.jsonl` (server).

### 5. Test split

Freeze the model revision, `min_pixels`/`max_pixels`, decoding, prompts, agent limits
and scoring rule on dev first. For the official run, use `--split test` with both
input overrides pointing to the verified R3 test directory. Keep a separate
run name for each pipeline. See [TV1](docs/tv1.md) for the handoff.

#### Change after the first test run

The first D test run (`D_test`, commit `2d8e984`) gave no answer for 126 of 300 questions. In 100 of
them the chart had a single series and no legend, but the model named a series and D stopped at the
legend step. The V7 plan skips this step for single-series charts, so D now checks the bar colors.
The fix was checked on dev and on new charts, before any test score was known. D was rerun
on all 300 questions as `D_test_v2`. The model, prompts, OCR settings and A are unchanged.

#### Swapped keywords

`D_main_test` (D with the R3 vision tools) still gave no answer for 86 of 300 test questions. In most
of them Qwen returned the axis label as `series`, for example series "Vàng" and category "Số huy chương"
on a chart with the bars Đồng, Bạc and Vàng. Both unanswered dev questions (`dev-3-1571` and `dev-1-1004`)
have the same error. D now swaps the keywords if the series is an axis label and the category is not.
With several bar colors the category must also be in the legend. Unclear cases still fail.
The error was noticed on test answers without their scores, so report test runs before and after this change.
The model, prompts, tools and settings are unchanged.

#### Axis title instead of a label

`D_swap_test` gave no answer for 27 of 300 test questions. In 10 of them Qwen returned the axis title as
`category`, for example "Năm" for "... vào năm 2016 ...". If the category is not an axis label, D now uses the axis
label named in the question. It must be the only one named, as a whole name with the same Vietnamese marks.
A label without a digit must also be capitalized in both places, because OCR can misread a label as a common
word such as "là".
Otherwise the question fails as before. The rule adds no model call.
This error was also noticed on test answers without their scores, and no dev question has it. Dev only shows
that the rule breaks nothing, so report test runs before and after this change.
The model, prompts, tools and settings are unchanged.

### Useful options

| option | meaning |
|---|---|
| `--split dev\|test\|all` | filter questions by their `split` field |
| `--limit N` | run at most N new questions (quick checks) |
| `--run-name NAME` | write to `runs/NAME` instead of `runs/<pipeline>_<split>` |
| `--set key.sub=value ...` | override a config value, e.g. `data.questions=/path/q.jsonl` |

## Configurations B and C

After installing the dev dependencies, run `python -m pytest -q tests/test_agent.py tests/test_agent_b.py` offline.
The tests generate images locally and script model replies. No Colab credentials, model weights or
dataset are needed. To also exercise the remote API in memory, install the optional test clients
with `python -m pip install fastapi httpx httpx2` and run `python -m pytest -q tests/test_remote.py`.

Only after TV2 confirms the server, set its URL and token in the environment.
For B, install Tesseract with `vie` and `eng` on the client first. From the
repository root, smoke-test one R3 dev question in each configuration.

```powershell
$py = '.\.venv\Scripts\python.exe'
if (Test-Path "$env:ProgramFiles\Tesseract-OCR\tesseract.exe") {
    $env:Path = "$env:ProgramFiles\Tesseract-OCR;$env:Path"
}
if ((Test-Path '.\.venv\tessdata\vie.traineddata') -and (Test-Path '.\.venv\tessdata\eng.traineddata')) {
    $env:TESSDATA_PREFIX = (Resolve-Path '.\.venv\tessdata').Path
}
$langs = & tesseract --list-langs
if ($langs -notcontains 'vie' -or $langs -notcontains 'eng') { throw 'Install vie and eng for Tesseract' }
$dev = & $py -m chartlens.tv1.hub --split dev
if ($LASTEXITCODE -ne 0) { throw 'R3 verification failed' }
$inputs = @("data.questions=$dev/questions.runner.jsonl", "data.image_root=$dev/images")
& $py -m chartlens.smoke
if ($LASTEXITCODE -ne 0) { throw 'Server check failed' }
& $py -m chartlens.run --pipeline C --split dev --limit 1 --run-name C_R3_dev_probe_02 --set @inputs
if ($LASTEXITCODE -ne 0) { throw 'C probe interrupted' }
& $py -m chartlens.run --pipeline B --split dev --limit 1 --run-name B_R3_dev_probe_02 --set @inputs
if ($LASTEXITCODE -ne 0) { throw 'B probe interrupted' }
```

The [TV1 dev stages](docs/tv1.md) use balanced prefixes of 12, 30 and 60 questions.
Start each stage with fresh run names, such as `C_R3_dev12_02` and `B_R3_dev12_02`.
Use `--limit 12` or `--limit 30` for the pilots and omit the limit for all 60.
On resume, the limit counts only new questions. If the server disconnects,
the runner leaves the interrupted ID pending. For a pilot, subtract the number
of saved rows from the stage size before resuming each pipeline.

### Colab check for B and C on 12 dev images

Use the client [notebook](notebooks/chartlens_colab.ipynb) with the updated
`main` checkout. After connecting to the server and loading
`samples, COMMON = load_split('dev')`, run the following in a new cell.
The existing A/D cells run different pipelines. Start with unused run names.

```python
!python -m chartlens.run --pipeline B --split dev --limit 12 --run-name B_R3_dev12_02 {COMMON}
!python -m chartlens.run --pipeline C --split dev --limit 12 --run-name C_R3_dev12_02 {COMMON}
!python -m chartlens.agent_errors "{RUNS}/B_R3_dev12_02/predictions.jsonl"
!python -m chartlens.agent_errors "{RUNS}/C_R3_dev12_02/predictions.jsonl"
```

Check that both files cover the same first 12 IDs. Compare `stop_reasons`,
`json_rejections` and `normalized_trailing_period` with the raw replies before
moving to 30 images. These summaries do not measure answer accuracy.

### Crop and zoom

Each question starts with image 0 and a fresh conversation. Example sequence of model replies,
one JSON object per turn:

```jsonl
{"action":"crop","image_id":0,"box":[100,50,300,150]}
{"action":"zoom","image_id":1,"factor":2}
{"action":"answer","value":12.5}
```

Use integer pixels in the selected image, with right and bottom edges excluded. Every successful
crop or zoom creates a new image ID. Earlier IDs remain selectable. Only the original and most recent
view are sent with the text history. To map a point back to the original, use
`View.to_original(x, y)` or add `(x / scale, y / scale)` to the recorded origin.

The `agent` settings in `configs/default.yaml` are provisional. Every model call consumes one turn,
including retries. A valid numeric answer on the final turn counts. The wall-clock timeout is
checked between steps. It cannot interrupt an in-flight request, but a late answer is discarded.
Use a new run name for changes to the prompt, code, inputs or limits.

### One action per turn

Both agents now show each JSON example on its own line and ask the model to stop
after one object. With `agent.allow_trailing_period=true`, the parser removes
one period immediately after the closing brace and validates the entire remaining
reply. It never chooses between multiple objects or executes a partial reply.
Extra output costs a turn and gets explicit feedback if a turn remains.
Use fresh runs for both agents on the same dev IDs. Preserve earlier runs.

### TV3 requests in B

Each call uses one turn. A grouped chart with no readable label can require
the full default budget of six turns, including the final answer.

```jsonl
{"action":"read_text","image_id":0}
{"action":"get_color","series":"Blue"}
{"action":"locate_bar","category":"2020"}
{"action":"read_value_label"}
{"action":"measure_value"}
{"action":"answer","value":6.2}
```

This example assumes a missing or ambiguous label. A successful label,
including zero, blocks interpolation. The agent may answer immediately.
Skip the color lookup for a single series. Only OCR selects a view. A new
OCR request clears all dependent selections. Later calls receive the
original image and live TV3 objects. Only JSON snapshots go into the trace.
See [TV3](docs/tv3.md) for geometry requirements.

Each entry in `trace.turns` has `type: "turn"` and represents one model call, including retries
and calls that failed before a reply arrived. A named tool request includes a `tool` object,
for example `{"name":"crop","executed":true}`. Rejected requests have `tool.executed: false`.
Answers and malformed JSON have no `tool` object. Count only `tool.executed: true` entries,
including failed executions. The original turn-level `executed` flag is kept for compatibility.
Inspect the raw reply, validation status, command, result and image path when available.
There is no fallback to another configuration.

### Check agent errors offline

Run this against one B or C predictions file. The command prints aggregate JSON,
leaves the file unchanged and needs neither labels nor a model server.

```bash
python -m chartlens.agent_errors runs/C_R3_dev_probe_02/predictions.jsonl
python -m chartlens.agent_errors runs/B_R3_dev_probe_02/predictions.jsonl
```

Each rate includes its count and denominator. A zero denominator gives `null`.
`invalid_json` measures syntax errors in the original model text, including
replies recovered by removing one period. `normalized_trailing_period` counts
validated recoveries marked in the trace. `json_rejections` counts turns
rejected at JSON decoding, including duplicate keys. These rates overlap.
For example, a forbidden tool followed by a period counts as both a raw syntax
error and a forbidden action. It never counts as an executed tool.
Syntax errors, invalid fields (including duplicate keys and invalid parameters)
and forbidden actions use all received replies, including retries. A failed
model call without a reply is counted separately. Rejected tool requests
include both forbidden actions and named tools with invalid arguments.
Tool failures use executed calls only. A retry is a subsequent model call
after a rejected reply or failed tool. A successful crop followed by a zoom
is a normal continuation. See the [handoff checks](docs/interfaces.md#configuration-c-checks).

## Outputs

Each run directory `runs/<pipeline>_<split>/` contains:

| file | content |
|---|---|
| `predictions.jsonl` | one record per question |
| `summary.json` | counts, stop reasons, mean latency/model time, call totals |
| `config.yaml`, `env.json`, `run.log` | exact config, code commit and package versions of the client, full log |
| `server.jsonl` | model settings, library versions and GPU of the server, one line per start or resume |
| `artifacts/` | B/C: intermediate views linked from the trace. D: marked bar (`<qid>_bar.png`) |

Each line of `predictions.jsonl` looks like this:

```json
{"dataset": "hanggio2105/chartlens-vi", "id": "2754", "qid": "2754", "config": "D", "chart_type": null,
 "status": "ok", "prediction": 6.2, "raw_output": "{\"series\": \"Malaysia\", \"category\": \"2016\"}",
 "num_model_calls": 1, "num_tool_calls": 4, "model_calls": 1, "tool_calls": 4,
 "model_time_s": 0.61, "latency_s": 2.41, "latency_ms": 2410,
 "stop_reason": "answered", "error": null, "trace": {"events": [], "keywords": {}, "ocr": [],
 "color": [], "bar": {}, "label": {"status": "success", "value": 6.2}, "value_source": "label"}}
```

- `id`, `latency_ms`, `model_calls` and `tool_calls` are the V7 names for `qid`, `latency_s`,
  `num_model_calls` and `num_tool_calls`. The runner fills them for every configuration.
  `dataset` is `data.hub.repo_id` from the config, which the scorer checks.
- `status` is `ok` when there is a prediction, otherwise `failed`. An `ok` answer can still be wrong.
- A/D use `trace.events`, with one entry per model or tool call, including calls that raised.
  B/C use `trace.turns` with nested tool requests.
- D skips the legend color step when all bars share one color (`trace.bar_colors` is 1).
- D swaps the two keywords when the printed labels show that Qwen put them in each other's field
  (`trace.keywords_swapped`). `trace.keywords` keeps the original reply.
- D replaces a category that is not an axis label with the only axis label named in the question
  (`trace.category_from_question`, `null` if not used).
- D reads the printed label first (`value_source: "label"`). It measures along the axis
  (`value_source: "axis"`) only when the label is missing or ambiguous, see `measure_reason`.

- `prediction` is `null` when there is no valid answer, and counts as wrong when scored.
- `latency_s` is wall-clock time per question, including network and server queueing.
  `model_time_s` is generation time on the server only. Use it when comparing configurations.
- Stop reasons:
  - all: `answered`, `oom`, `timeout`, `model_error`, `error`
  - A: `no_number`
  - B/C: `max_turns`, `input_error`
  - D: `keyword_json_invalid` (syntax), `keyword_schema_invalid` (fields or types), `not_found:<step>`, `not_implemented:<step>`, `tool_error:<step>`

### Resume and re-run

- **Resume:** run the same command again. Questions already in `predictions.jsonl` are skipped.
  On Colab, keep `run.output_dir` on Drive.
- **Lost server:** if the server stays unreachable after the retries, the run stops without recording
  the current question. Redeploy, set the new `CHARTLENS_URL` and run the same command to resume.
  Timeouts are recorded as valid failures and are not rerun.
- **Start over:** use a new `--run-name`.
- A run will not resume if `model` or `seed` changed. B/C also check `agent` and `data`.
  B checks `toolkit` and `vision`. Before calling the shared runner, the B/C CLI
  checks `agent_pipeline.txt` and any existing prediction rows. To resume, keep
  the original config snapshot and one record per unique `qid`. The marker keeps
  pipeline identity separate from the common config snapshot.

## Shared model server

One server serves every run. Start it from a terminal with the Colab CLI installed
(`uv tool install google-colab-cli`) and logged in (`colab sessions`):

```bash
scripts/deploy_colab_server.sh      # T4 session, upload code, load model, open tunnel, smoke test
colab stop -s chartlens-server      # stop it (it uses compute units while running)
```

The script prints the `CHARTLENS_URL` and `CHARTLENS_TOKEN` exports and saves them in
`~/.config/chartlens/`. Re-run it to redeploy: the token is kept, but the URL changes.
`notebooks/chartlens_server.ipynb` does the same from the Colab UI.

Limits:
- The server lives only as long as the Colab session.
- Requests are handled one at a time.
- The client retries gateway errors (502/503/504/524/530).

## Integration

**Calling the model** (any configuration):

```python
from chartlens.config import load_config
from chartlens.model import load_model

model = load_model(load_config("configs/default.yaml"))   # client for the shared server
model.ask(image, "question")                              # PIL image or path + text -> str
model.chat([{"role": "user", "content": [
    {"type": "image", "image": image}, {"type": "text", "text": "..."}]}])
model.num_calls, model.total_model_time_s
```

**TV3 vision tools:** Install Tesseract with Vietnamese and English, then
run `python -m pip install -e ".[vision]"`. See [the TV3 guide](docs/tv3.md)
for the five tools, the single-image inspector and the B/D handoff.
D passes the run's `vision` settings to `read_text`. B binds the same
settings with `chartlens.tools.with_settings(cfg["vision"])`.

**Toolkit for D:** the module named by `toolkit` in the config (default `chartlens.tools`)
must provide the five functions in `src/chartlens/toolkit.py`. On failure, raise
`chartlens.toolkit.ToolNotFound`. Sample 2754 (Malaysia, 2016) should pass every step.

**New configuration:** write a callable `Sample -> dict` that returns the record keys
in `chartlens/schema.py`, then register it in `chartlens/pipelines/__init__.py`. The runner,
logging and resume work unchanged.
