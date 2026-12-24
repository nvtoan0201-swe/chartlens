# ChartLens

LM05: Multimodal Agents for Visual Reasoning in Question Answering on Complex Charts.

Three configurations on ChartBench numeric questions (NQA), all using **Qwen2.5-VL-3B-Instruct**
served from one shared Colab T4:

- **A, direct answer.** The original image and the question go to Qwen, which returns a single number.
- **C, crop and zoom agent.** Qwen answers immediately or requests one image operation per turn.
  The agent validates the request and returns the actual image to Qwen. No OCR or D toolkit is needed.
- **D, fixed pipeline.** Qwen extracts keywords (series, category), then toolkit functions run in a fixed
  order: read text → legend color → find bar → measure value along the axis.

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
  prompts.py         prompts for A, C and D
  pipelines/         direct.py (A), agent.py (C), fixed.py (D), registry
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

For the Vietnamese dev split, extract `data/runner/dev60_runner.zip` into `data/`
if those paths are unused. The archive contains the runner's `qid` and `split`
fields. Keep other splits in separate directories.

### 4. Run A, C and D on dev

```bash
python -m chartlens.run --pipeline A --split dev
python -m chartlens.run --pipeline C --split dev --limit 1
python -m chartlens.run --pipeline D --split dev   # needs the toolkit module, see Integration
```

For A and D on Colab, open `notebooks/chartlens_colab.ipynb` (a CPU runtime is enough) and run the cells top to bottom.
Results are written to Google Drive.

### 5. Test split

Run the test split only after freezing the following on dev: model revision, `min_pixels`/`max_pixels`,
decoding, prompts, agent limits and the scoring rule.

```bash
python -m chartlens.run --pipeline A --split test
python -m chartlens.run --pipeline C --split test
python -m chartlens.run --pipeline D --split test
```

Predictions are in `runs/<pipeline>_test/predictions.jsonl`.

### Useful options

| option | meaning |
|---|---|
| `--split dev\|test\|all` | filter questions by their `split` field |
| `--limit N` | run at most N new questions (quick checks) |
| `--run-name NAME` | write to `runs/NAME` instead of `runs/<pipeline>_<split>` |
| `--set key.sub=value ...` | override a config value, e.g. `data.questions=/path/q.jsonl` |

## Configuration C

After installing the dev dependencies, run `python -m pytest -q tests/test_agent.py` offline.
The tests generate images locally and script model replies. No Colab credentials, model weights or
dataset are needed. To also exercise the remote API in memory, install the optional test clients
with `python -m pip install fastapi httpx httpx2` and run `python -m pytest -q tests/test_remote.py`.

For a real run on Windows PowerShell, supply the shared server URL and token through the environment
and put the dev questions and images in place as above. From the repository root:

```powershell
.\.venv\Scripts\python.exe -m chartlens.smoke
.\.venv\Scripts\python.exe -m chartlens.run --pipeline C --split dev --limit 1
```

Each question starts with image 0 and a fresh conversation. Example sequence of model replies,
one JSON object per turn:

```jsonl
{"action":"crop","image_id":0,"box":[100,50,300,150]}
{"action":"zoom","image_id":1,"factor":2}
{"action":"answer","value":12.5}
```

Use integer pixels in the selected image, with right and bottom edges excluded. Every successful
operation creates a new image ID. Earlier IDs remain selectable. Only the original and most recent
view are sent with the text history. To map a point back to the original, use
`View.to_original(x, y)` or add `(x / scale, y / scale)` to the recorded origin.

The `agent` settings in `configs/default.yaml` are provisional. Every model call consumes one turn,
including retries. A valid numeric answer on the final turn counts. The wall-clock timeout is
checked between steps. It cannot interrupt an in-flight request, but a late answer is discarded.
Use a new run name for changes to the prompt or limits, for example:

```bash
python -m chartlens.run --pipeline C --split dev --run-name C_dev_4turns --set agent.max_turns=4
```

Each entry in `trace.turns` has `type: "turn"` and represents one model call, including retries
and calls that failed before a reply arrived. A named tool request includes a `tool` object,
for example `{"name":"crop","executed":true}`. Rejected requests have `tool.executed: false`.
Answers and malformed JSON have no `tool` object. Count only `tool.executed: true` entries,
including failed executions. The original turn-level `executed` flag is kept for compatibility.
Inspect the raw reply, validation status, command, result and image path when available.
There is no fallback to another configuration.

### Check Agent C errors offline

Run this against one C predictions file. The command prints aggregate JSON,
leaves the file unchanged and needs neither labels nor a model server.

```bash
python -m chartlens.agent_errors runs/C_dev/predictions.jsonl
```

Each rate includes its count and denominator. A zero denominator gives `null`.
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
| `config.yaml`, `env.json`, `run.log` | exact config, package versions, full log |
| `artifacts/` | C: intermediate views linked from the trace. D: marked bar (`<qid>_bar.png`) |

Each line of `predictions.jsonl` looks like this:

```json
{"qid": "2754", "config": "D", "chart_type": "vertical_grouped",
 "prediction": 35.2, "raw_output": "{\"series\": \"Malaysia\", \"category\": \"2016\"}",
 "num_model_calls": 1, "num_tool_calls": 4, "model_time_s": 0.61, "latency_s": 2.41,
 "stop_reason": "answered", "error": null, "trace": {"keywords": {}, "ocr": [], "bar": {}}}
```

- `prediction` is `null` when there is no valid answer, and counts as wrong when scored.
- `latency_s` is wall-clock time per question, including network and server queueing.
  `model_time_s` is generation time on the server only. Use it when comparing configurations.
- Stop reasons:
  - all: `answered`, `oom`, `error`
  - A: `no_number`
  - C: `max_turns`, `timeout`, `model_error`
  - D: `keyword_parse_failed`, `not_found:<step>`, `not_implemented:<step>`, `tool_error:<step>`

### Resume and re-run

- **Resume:** run the same command again. Questions already in `predictions.jsonl` are skipped.
  On Colab, keep `run.output_dir` on Drive.
- **Start over:** delete the run directory, or use a new `--run-name`.
- A run will not resume if `model` or `seed` changed since it started. C also checks `agent`.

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

**TV3 vision tools:** Install Tesseract with Vietnamese and English, then
run `python -m pip install -e ".[vision]"`. See [the TV3 guide](docs/tv3.md)
for the five tools, the single-image inspector and the B/D handoff.

**Toolkit for D:** the module named by `toolkit` in the config (default `chartlens.tools`)
must provide the four functions in `src/chartlens/toolkit.py`. On failure, raise
`chartlens.toolkit.ToolNotFound`. Sample 2754 (Malaysia, 2016) should pass every step.

**New configuration:** write a callable `Sample -> dict` that returns the record keys
in `chartlens/schema.py`, then register it in `chartlens/pipelines/__init__.py`. The runner,
logging and resume work unchanged.
