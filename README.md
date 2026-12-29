# ChartLens

LM05: Multimodal Agents for Visual Reasoning in Question Answering on Complex Charts.

Two configurations on ChartBench numeric questions (NQA), both using **Qwen2.5-VL-3B-Instruct**
served from one shared Colab T4:

- **A, direct answer.** The original image and the question go to Qwen, which returns a single number.
- **D, fixed pipeline.** Qwen extracts keywords (series, category), then toolkit functions run in a fixed
  order: read text → legend color → find bar → measure value along the axis.

The model runs only on the shared server (Colab T4, about 7 GB in fp16). Every run calls it
over HTTP, so running A and D needs no GPU.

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
  prompts.py         prompts for A and D
  pipelines/         direct.py (A), fixed.py (D), registry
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

### 4. Run A and D on dev

```bash
python -m chartlens.run --pipeline A --split dev
python -m chartlens.run --pipeline D --split dev   # needs the toolkit module, see Integration
```

On Colab, open `notebooks/chartlens_colab.ipynb` (a CPU runtime is enough) and run the cells top to bottom.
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

Run the test split only after freezing the following on dev: model revision, `min_pixels`/`max_pixels`,
decoding, prompts and the scoring rule.

```bash
python -m chartlens.run --pipeline A --split test
python -m chartlens.run --pipeline D --split test
```

Predictions are in `runs/A_test/predictions.jsonl` and `runs/D_test/predictions.jsonl`.

#### Change after the first test run

The first D test run (`D_test`, commit `2d8e984`) gave no answer for 126 of 300 questions. In 100 of
them the chart had a single series and no legend, but the model named a series and D stopped at the
legend step. The V7 plan skips this step for single-series charts, so D now checks the bar colors.
The fix was checked on dev and on new charts, before any test score was known. D was rerun
on all 300 questions as `D_test_v2`. The model, prompts, OCR settings and A are unchanged.

### Useful options

| option | meaning |
|---|---|
| `--split dev\|test\|all` | filter questions by their `split` field |
| `--limit N` | run at most N new questions (quick checks) |
| `--run-name NAME` | write to `runs/NAME` instead of `runs/<pipeline>_<split>` |
| `--set key.sub=value ...` | override a config value, e.g. `data.questions=/path/q.jsonl` |

## Outputs

Each run directory `runs/<pipeline>_<split>/` contains:

| file | content |
|---|---|
| `predictions.jsonl` | one record per question |
| `summary.json` | counts, stop reasons, mean latency/model time, call totals |
| `config.yaml`, `env.json`, `run.log` | exact config, code commit and package versions of the client, full log |
| `server.jsonl` | model settings, library versions and GPU of the server, one line per start or resume |
| `artifacts/` | D: image with the located bar marked (`<qid>_bar.png`) |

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
- `trace.events` has one entry per model or tool call, including calls that raised.
- D skips the legend color step when all bars share one color (`trace.bar_colors` is 1).
- D reads the printed label first (`value_source: "label"`). It measures along the axis
  (`value_source: "axis"`) only when the label is missing or ambiguous, see `measure_reason`.

- `prediction` is `null` when there is no valid answer, and counts as wrong when scored.
- `latency_s` is wall-clock time per question, including network and server queueing.
  `model_time_s` is generation time on the server only. Use it when comparing configurations.
- Stop reasons:
  - both: `answered`, `oom`, `timeout`, `model_error`, `error` (anything outside a model or tool call)
  - A: `no_number`
  - D: `keyword_json_invalid` (syntax), `keyword_schema_invalid` (fields or types), `not_found:<step>`, `not_implemented:<step>`, `tool_error:<step>`

### Resume and re-run

- **Resume:** run the same command again. Questions already in `predictions.jsonl` are skipped.
  On Colab, keep `run.output_dir` on Drive.
- **Lost server:** if the server stays unreachable after the retries, the run stops without recording
  the current question. Redeploy, set the new `CHARTLENS_URL` and run the same command to resume.
  Timeouts are recorded as valid failures and are not rerun.
- **Start over:** delete the run directory, or use a new `--run-name`.
- A run will not resume if `model` or `seed` changed since it started.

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

**Toolkit for D:** the module named by `toolkit` in the config (default `chartlens.tools`)
must provide the five functions in `src/chartlens/toolkit.py`. On failure, raise
`chartlens.toolkit.ToolNotFound`. Sample 2754 (Malaysia, 2016) should pass every step.

**New configuration:** write a callable `Sample -> dict` that returns the record keys
in `chartlens/schema.py`, then register it in `chartlens/pipelines/__init__.py`. The runner,
logging and resume work unchanged.
