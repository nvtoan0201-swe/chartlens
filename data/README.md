# Input format

Questions and images. Gold answers stay in a separate file that pipelines never read.

`questions.jsonl`, one question per line:

| field        | type | notes                                                                 |
|--------------|------|-----------------------------------------------------------------------|
| `qid`        | str  | unique question id, shared key across configurations                      |
| `image`      | str  | path relative to `data.image_root` (or absolute)                      |
| `question`   | str  | numeric question (NQA)                                                |
| `chart_type` | str  | `vertical_grouped`, `horizontal_grouped`, or `vertical_simple_labeled` |
| `split`      | str  | `dev` or `test` (split by image; sample 2754 is in `dev`)             |

See `example_questions.jsonl` for the format. Images go in `data/images/` (git-ignored).
