# AGENTS.md

Basic working rules for anyone (human or coding agent) changing this repository.

## Project

LM05 chart QA research code: Qwen2.5-VL-3B-Instruct inference (`model/`), configuration A
(`pipelines/direct.py`), configuration D (`pipelines/fixed.py`) and a model server (`serve.py`).
See README.md for how to run.

## V7 responsibilities

- Check the [team handoffs](docs/requirements.md#team-handoffs) and the relevant
  pages of the [V7 plan](docs/LM05-Phan-cong-V7.pdf) before editing.
- Keep work within the assigned role. TV1 owns data and evaluation (page 3),
  TV2 owns Qwen, A, D and the inference runner (page 4), TV3 owns the vision
  tools (page 5), and TV4 owns the B/C agent loop (page 6).
- Use the [interface guide](docs/interfaces.md) to coordinate cross-role changes.
  During TV1 work, document required changes to other components for their owners.
  Keep their implementations intact unless the user requests a joint change.
- Follow the [experiment protocol](docs/experiment.md) for table-level splits,
  label review, scoring and reporting. The V7 targets may differ from the current code.

## Experimental integrity

- All settings live in `configs/default.yaml`. Do not hard-code paths, model names or decoding values.
- Decoding stays greedy. Do not change `model.*`, prompts or parsing after the dev split is frozen.
  If a change is unavoidable, use a new run name and rerun every affected configuration.
- Pipelines never read gold answers. Every record is keyed by `qid`.
- A failure is a record with `prediction: null` and a specific `stop_reason`, never a skipped question.
- No silent fallbacks. For example, D does not fall back to A, and a tool failure is reported as such.
- Do not edit or delete files in `runs/` by hand; rerun instead.

## Interfaces

- Stable interfaces: `load_model` / `ask` / `chat`, record keys in `schema.RECORD_DEFAULTS`,
  the toolkit contract in `toolkit.py`, the `questions.jsonl` format, `pipelines.build_pipeline`.
- Changing one of them must be agreed first and documented in README.md in the same change.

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
