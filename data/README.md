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
