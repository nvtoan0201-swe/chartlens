# ChartLens

LM05: Multimodal Agents for Visual Reasoning in Question Answering on Complex Charts.

Two configurations on ChartBench numeric questions (NQA), both using **Qwen2.5-VL-3B-Instruct**
served from one shared Colab T4:

- **A, direct answer.** The original image and the question go to Qwen, which returns a single number.
- **D, fixed pipeline.** Qwen extracts keywords (series, category), then toolkit functions run in a fixed
  order: read text → optional legend color → locate bar → read printed value.
  D interpolates from axis ticks only for a missing or ambiguous label.

The model runs only on the shared server (Colab T4, about 7 GB in fp16). Every run calls it
over HTTP, so running A and D needs no GPU.

## V7 project guide

- [Original plan (PDF, Vietnamese)](docs/LM05-Phan-cong-V7.pdf)
- [Course deliverables, research scope and team roles](docs/requirements.md)
- [Data, model and tool interfaces](docs/interfaces.md)
- [Experiment checklist and scoring](docs/experiment.md)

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

Place `questions.jsonl` and the images folder (format in `data/README.md`):

```
data/dev/questions.jsonl
data/dev/images/...
data/test/questions.jsonl
data/test/images/...
```

Or point to them anywhere with `--set data.questions=... data.image_root=...`.

### 4. Run A and D on dev

```bash
python -m chartlens.run --pipeline A --split dev
python -m chartlens.run --pipeline D --split dev   # needs the toolkit module, see Integration
```

On Colab, open `notebooks/chartlens_colab.ipynb` (a CPU runtime is enough) and run the cells top to bottom.
Results are written to Google Drive.

### 5. Test split

Run the test split only after freezing the following on dev: model revision, `min_pixels`/`max_pixels`,
decoding, prompts and the scoring rule.

```bash
python -m chartlens.run --pipeline A --split test
python -m chartlens.run --pipeline D --split test
```

Predictions are in `runs/A_test/predictions.jsonl` and `runs/D_test/predictions.jsonl`.

### Useful options

| option | meaning |
|---|---|
| `--split dev\|test\|all` | select the split folder. For `all`, specify both input paths explicitly |
| `--limit N` | run at most N new questions (quick checks) |
| `--run-name NAME` | write to `runs/NAME` instead of `runs/<pipeline>_<split>` |
| `--set key.sub=value ...` | override a config value, e.g. `data.questions=/path/q.jsonl` |

## Outputs

Each run directory `runs/<pipeline>_<split>/` contains:

| file | content |
|---|---|
| `predictions.jsonl` | one record per question |
| `summary.json` | counts, stop reasons, mean latency/model time, call totals |
| `config.yaml`, `env.json`, `run.log` | exact config, package versions, full log |
| `artifacts/` | D: image with the located bar marked (`<qid>_bar.png`) |

Each line of `predictions.jsonl` looks like this:

```json
{"dataset": "ChartBench-VI", "id": "demo-001", "config": "A",
 "prediction": 6.2, "raw_output": "6,2", "status": "ok", "stop_reason": "answered",
 "model_calls": 1, "tool_calls": 0, "latency_ms": 2410, "trace": {},
 "qid": "demo-001", "chart_type": null, "num_model_calls": 1, "num_tool_calls": 0,
 "model_time_s": 0.61, "latency_s": 2.41, "error": null}
```

- V7 evaluation uses `(id, config)`. The runner keeps `qid`, `num_*_calls` and `latency_s` for compatibility.
  Start a new run for V7. Use `latency_ms` for wall time in milliseconds.
- `status` is `ok` for a numeric prediction and `failed` for a null prediction (scored wrong).
  Correctness is determined separately by the evaluator.
- A accepts decimal commas and dots. For ambiguous grouping, model output defaults to
  decimal point (`1.234` = 1.234). For Vietnamese source text use `parse_number(text, decimal_mark=",")`.
  No automatic percent rescaling or rounding is applied.
- `latency_s` is wall-clock time per question, including network and server queueing.
  Remote `model_time_s` measures the server's model call, excluding network and queueing.
- Stop reasons:
  - both: `answered`, `oom`, `error`
  - A: `no_number`
  - D: `keyword_parse_failed`, `not_found:<step>`, `not_implemented:<step>`, `tool_error:<step>`

### Resume and re-run

For V7 experiments, preserve every run directory. Use a new `--run-name` for
a fresh run. The cleanup option below applies only to disposable scratch runs
outside `runs/`.

- **Resume:** run the same command again. Questions already in `predictions.jsonl` are skipped.
  On Colab, keep `run.output_dir` on Drive.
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
- The client retries gateway errors (502/503/504/524).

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

**Toolkit for D:** the module named by `toolkit` in the config (default `chartlens.tools`)
must implement the [V7 toolkit contract](src/chartlens/toolkit.py). The vision implementation
is supplied separately. Use the same functions for B and D. The loader accepts `legend_color`
and `find_bar` as legacy names for `get_color` and `locate_bar`.

`read_value_label(image, ocr, bar)` returns `{"status": "success", "value": 6.2}` for a
reliable numeric label. Return `{"status": "missing"}` or `{"status": "ambiguous"}` to
request interpolation. Raise an exception for an execution failure. Failed calls count
once. See `trace.validation`, `trace.steps`, `trace.label_status` and `trace.value_source`.

**New configuration:** write a callable `Sample -> dict` that returns the record keys
in `chartlens/schema.py`, then register it in `chartlens/pipelines/__init__.py`. The runner,
logging and resume work unchanged.
