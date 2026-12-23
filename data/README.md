# ChartLens data formats

## Current loader

The [default config](../configs/default.yaml) reads `data/questions.jsonl`
and `data/images/`. Follow the [current example](example_questions.jsonl)
for the loader's `qid` and `split` fields. The default CLI selects rows
with `"split": "dev"`. The example illustrates the format only.

## V7 handoff from TV1

Prepare one package per split, each containing `images/` and `questions.jsonl`.
The [V7 input example](../docs/interfaces.md#tv1-data) requires coordination
with TV2 before the current runner can consume it directly.

`questions.jsonl`, one question per line:

| field        | type | notes                                                                 |
|--------------|------|-----------------------------------------------------------------------|
| `id`         | str  | unique question ID shared across configurations, preserve leading zeros |
| `image`      | str  | path relative to `data.image_root` (or absolute)                      |
| `question`   | str  | one Vietnamese numeric question (NQA) per image                        |

Keep answers, units, chart types, source paths and `table_id` in separate evaluation files.
Do not pass these files to the pipelines. Keep the data packages out of Git.

## V7 sampling plan

Target 10 dev images from train and 50 test images for each of:

- `vertical_multi`, `horizontal_multi`
- `vertical_single`, `horizontal_single`
- `vertical_single_wi_anno`, `horizontal_single_wi_anno`

Before inference, check that dev and test share no source table IDs. If sample 2754
or a variant helped tune prompts or tools, exclude the entire table from the main
evaluation. Freeze the audited IDs and labels first. Report the actual sample counts.

## Build the TV1 handoff

Run these commands from the repository root with the private translation
manifests, the original ChartBench files and the matching fonts installed.
Use a new output directory for each revision. Keep all artifacts outside Git.

```bash
python -m pip install -e ".[dev]"
python -m chartlens.prepare_tv1 --train-bar ../train/bar --test-bar ../test/bar --index ../test.jsonl --translations ../dev60/translations.json --output ../handoff/dev
python -m chartlens.prepare_tv1 --test-bar ../test/bar --index ../test.jsonl --translations ../test299/translations.json --dev-answers ../handoff/dev/tv1/answers.jsonl --output ../handoff/test
```

The manifest contains `split` (defaults to dev), `per_type` before exclusions,
`fonts`, `palettes`, `positions`, a relative `glossary` path and `samples`.
Each sample specifies `id`, `chart_type`, `chart` (folder name), `table_id`,
`series`, `category`, `category_key`, `source_question`, `question` and `unit`.
The optional `value_axis` captures units visible in the source image.
The glossary separates titles, category axes, value axes and tick/series labels.
Confirm the visible ticks and the first displayed series for single bars.
The renderer uses the configured seed and expands the canvas for dense charts.
Inspect the images and review any overlap warnings before release.

Each build creates two ZIP files with identical images. Extract the **runner**
ZIP for the current loader, or **v7** for an ID-aware loader. Use the extracted
`questions.jsonl` and `images/` as `data.questions` and `data.image_root`.
Select the matching split for the current runner. Keep `tv1/`, translations
and the glossary private. The translation manifest contains source-cell keys.

### Candidate counts and review policy

The initial dev build covers 60 images from 60 tables. The test manifest
covers 300 images from 100 tables, with no shared table IDs across splits.
The builder checks each ID against the NQA index, source question, series,
category and table fingerprint. See `tv1/label_audit.csv` for the original
cell, label, check, exclusion reason and scoring label. No source corrections
are applied. A blank reviewer field does not imply independent verification.

- 268 test labels are exact. The other 32 agree with one-decimal float
  formatting, including two cases that differ from decimal half-up rounding.
  Keep the source label when the exact cell passes Acc@5%.
- Exclude a rounded label if the exact cell would fail Acc@5%. This affects
  ID 3699. It leaves 299 images across 100 tables, 49 vertical single bars
  with annotations and 50 per other type. Any proposed correction requires a
  second reviewer before reissuing the split.
- The default assumes 2754 was used only for illustration. If that table
  influenced tuning, add `--exclude-table-of 2754` to the test command to
  drop both 2754 and 754. This leaves 297 images from 99 tables. Freeze the
  final IDs before inference and score every configuration on exactly that set.

## Offline evaluation

Run only after collecting predictions. Point the CLI at the answer file for
one split and the corresponding runs. A file can contain multiple configurations.

```bash
python -m chartlens.evaluate --answers ../handoff/test/tv1/answers.jsonl --predictions ../handoff/test/A/predictions.jsonl ../handoff/test/B/predictions.jsonl ../handoff/test/C/predictions.jsonl ../handoff/test/D/predictions.jsonl --output ../handoff/test/evaluation
```

The default requires four complete runs (1,196 rows for 299 IDs). For a
partial dev integration check, pass e.g. `--configs AD` with only A and D.
Both the current runner and [V7 records](../docs/interfaces.md#pipelines--tv1)
are supported. Use string IDs. A null prediction needs a stop reason.
Unexpected, missing and duplicate keys stop scoring. Invalid answers count
as wrong. Keep the raw trace for diagnosis.

Supply numbers in the question's unit. JSON numbers use decimal points.
String predictions accept a matching unit suffix, `6,2` and `1.234,5`.
By default `1.234` means a decimal. Use `--convention vi` only for strings
declared to use Vietnamese grouping, where it means 1234. Ratios are never
silently scaled. Resolve unit conversions before scoring and document them.

The [results notebook](../notebooks/tv1_evaluation.ipynb) uses the same
evaluator. `scores.json` covers overall and per-type micro and table-macro
accuracy, MRE and denominator, call counts, tool use, latency, missing
predictions and paired differences with percentile intervals (2,000 table
resamples by default, seed from config). `per_question.jsonl` includes
answers and A/B disagreements. Keep both files private. Use execution
traces for the additional error analysis in the [protocol](../docs/experiment.md).
