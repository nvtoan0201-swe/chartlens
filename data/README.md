# Input format

Use separate `data/dev/` and `data/test/` folders. Each contains `images/` and
`questions.jsonl`. See [example_questions.jsonl](example_questions.jsonl).

`questions.jsonl`, one question per line:

| field        | type | notes                                                                 |
|--------------|------|-----------------------------------------------------------------------|
| `id`         | str  | unique question ID shared across configurations, preserve leading zeros |
| `image`      | str  | path relative to `data.image_root` (or absolute)                      |
| `question`   | str  | one Vietnamese numeric question (NQA) per image                        |

Keep answers, units, chart types, source paths and `table_id` in separate evaluation files.
Do not pass these files to the pipelines. The loader also accepts legacy `qid` and filters
legacy rows by `split` when present. A file without split fields must contain only the requested split.

## V7 sampling plan

Target 10 dev images from train and 50 test images for each of:

- `vertical_multi`, `horizontal_multi`
- `vertical_single`, `horizontal_single`
- `vertical_single_wi_anno`, `horizontal_single_wi_anno`

Before inference, check that dev and test share no source table IDs. If sample 2754
or a variant helped tune prompts or tools, exclude the entire table from the main
evaluation. Freeze the audited IDs and labels first. Report the actual sample counts.
