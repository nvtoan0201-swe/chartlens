# AGENTS.md

Basic working rules for anyone (human or coding agent) changing this repository.

## Project

ChartLens studies numeric question answering on Vietnamese bar charts.
Read [V7 scope and team roles](docs/requirements.md) before changing a pipeline.
Consult the [original V7 plan](docs/LM05-Phan-cong-V7.pdf) for task details and acceptance criteria.
Check the [registry](src/chartlens/pipelines/__init__.py) for available configurations
and the [README](README.md) for run commands. The V7 plan covers A–D.

## Experimental integrity

- All settings live in `configs/default.yaml`. Do not hard-code paths, model names or decoding values.
- Follow the [experiment protocol](docs/experiment.md). Keep source tables disjoint across dev
  and test. Tune on dev only. Freeze IDs, labels, model revision, greedy decoding, prompts,
  tool settings, budgets, parsing and scoring before test. If a change is unavoidable,
  use a new run name and rerun every affected configuration.
- Use only the Vietnamese image and question for inference. Keep gold answers, table data,
  chart type, printed-label flags and other configurations' predictions out of model and tool inputs.
- Write one prediction per `(id, config)`. Preserve string IDs. `Sample.qid` is the internal alias.
- A failure is a record with `prediction: null` and a specific `stop_reason`, never a skipped question.
- Never substitute another configuration's answer. Resume missing rows only and preserve
  recorded failures. Do not edit or delete files in `runs/` by hand.

## Configuration rules

- A answers directly with no tools. B and C share the loop, base instructions, limits and
  retry rules. Allow immediate answers. Enforce C's crop/zoom-only permissions in code.
- B and D use the same five vision functions. D calls `read_value_label` before measuring.
  Only `missing` and `ambiguous` trigger interpolation. A valid zero is an answer.
- Count each model turn, including corrections. Count executed tools even on failure.
  Log rejected requests separately. Keep raw outputs and enough trace data to diagnose errors.

## Interfaces

- Follow the [V7 interfaces](docs/interfaces.md) when changing the loader, shared model API,
  toolkit, agent, runner or evaluator. New question files contain only `id`, `image` and `question`.
- Preserve `load_model` / `ask` / `chat`, `pipelines.build_pipeline`, `schema.RECORD_DEFAULTS`
  and compatibility aliases. The runner maps internal counts to `model_calls` and
  `tool_calls`. Use `latency_ms` for V7 reporting.
- Agree on shared interface changes first. Update README.md, the affected docs and tests
  in the same change.

## Code

- Python ≥ 3.10, PyTorch + Hugging Face Transformers, target Colab T4 (fp16, sdpa, ~7 GB model).
- Keep it simple: plain functions/classes, no new frameworks. Match the surrounding style.
- Import torch/transformers lazily so tests and the remote client run without them.
- English for code, comments and docs.
- Add dependencies only in `pyproject.toml`, in the right extra (`model`, `serve`, `dev`).

## Before committing

- Run `pytest`. It runs CPU-only with fake models. Add a test for any behavior you change.
- If model or server code changed, redeploy the server and run `python -m chartlens.smoke` against it.
- Never commit secrets (`CHARTLENS_TOKEN`), data, images or `runs/`.
