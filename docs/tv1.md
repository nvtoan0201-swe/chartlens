# TV1 · ChartBench-VI preparation and scoring

The TV1 code lives in `src/chartlens/tv1/`. The existing model, tool interfaces,
agent code, runner and shared configuration remain unchanged. See the
[team plan](LM05-Phan-cong-V7.pdf) and [experiment protocol](experiment.md).

## Reproduce the working set

Run from the repo in PowerShell. The local data root is separate from Git.
Use a fresh output folder for a rebuild so the previous audit stays intact.

```powershell
python -m pip install -e ".[dev,tv1]"
$env:CHARTBENCH_ROOT = 'E:\ChartBench'
$root = $env:CHARTBENCH_ROOT
python -m chartlens.tv1.fetch --source "$root\source"
python -m chartlens.tv1.prepare --source "$root\source" --out "$root\v7" --sample-2754 illustration --seed 42
```

The downloader reads only the ZIP directory and selected member ranges from
[ChartBench at the pinned revision](https://huggingface.co/datasets/SincereX/ChartBench/tree/51b61313de59e800696b2bf9775c3fae17e12bcb).
It also fetches the original test index. The default 24 train candidates per
type are deterministic windows in archive order. Each type starts at a
different position. This is a convenience sample for development. Do not
describe it as random sampling from the full training set.

The reader takes numeric questions from the individual QA files and checks
the test questions against the published index. For train, the headers after
the first field supply the tick labels. Each row supplies a series and a
single-series rendering uses the first row. For test, the categories and
series come from `x_data` and `legend`. The cell locator matches the question
against labels independently of the numeric answer. Table IDs use normalized
displayed categories, series and numeric cells. The selector visits candidates
in numeric order and skips tables already selected or present in test.

The [glossary](../configs/tv1_vi.yaml) contains Vietnamese terminology and
unit mappings from the source chart axes. Verify those mappings again if the
source revision changes. Missing translations stop the build for review.
The seed distributes two fonts, three palettes and two legend positions.

The team confirmed that 2754 and 754 were viewed as illustrations only.
Use `--sample-2754 tuned` if this changes. That setting holds out both
questions. The default `unknown` also holds out their table.

## Dev handoff

| Under the output directory | Audience and purpose |
| --- | --- |
| `dev12.zip`, `dev30.zip`, `dev60.zip` | Share with TV2–TV4 for integration. Each has equal representation of all six chart types. |
| `dev/`, `test/` | Redrawn PNGs and the two inference formats. Use the test split only after review and freeze. |
| `private/review.html` | Open locally. Compare source and redraw, filter flagged cases and inspect questions. Keep the source directory in place. |
| `private/label_audit.csv`, `private/checks.csv` | Target cells, units, source and provisional scoring labels, discrepancies and axis warnings. Join by ID. |
| `private/review.jsonl`, `private/inventory.json` | Translation and rendering records, split counts and provenance. |
| `private/dev.answers.jsonl`, `private/test.answers.jsonl` | TV1 scoring inputs. Keep test labels private. |

After extracting a ZIP, point the existing CLI at `questions.runner.jsonl`
and its sibling `images/` directory. This example uses the first 12 dev
images directly, with the shared server already configured.

```powershell
python -m chartlens.run --pipeline A --split dev --limit 12 --run-name A_dev12 --set "data.questions=$root\v7\dev\questions.runner.jsonl" "data.image_root=$root\v7\dev\images" "run.output_dir=$root\runs"
```

`questions.jsonl` contains only `id`, `image` and `question` as specified by V7.
`questions.runner.jsonl` uses `qid`, `image`, `question` and `split` for the
current loader. Both refer to the same files and neither contains an answer,
unit, chart type or table ID. Keep the prefixes and leading zeros in IDs.

## Label review before test

Automated checks are provisional. Inspect both plots, the source table and the
translated question. Axis checks are heuristics. They do not rename axes or
exclude cases. An empty layout warning list does not replace visual inspection.

Preserve the raw inputs. Compare each source label with the exact target cell.
A mismatch that matches one-decimal half-up rounding retains the original
label. A tie matching only floating-point formatting is marked for review.
Check the source convention before deciding. No label is changed automatically.

Work on copies of the audit and answer files. For a verified original label
set `decision` to `keep`, and fill `answer` and `scoring_label` with the approved
number in question units. Record the reviewer and supporting details in
`reviewer` and `review_notes`. Keep the automatic `evidence` for comparison.
For corrections, obtain a second review and fill in `second_reviewer`. Use
`corrected` on the approved copy and preserve `source_label`. If unresolved,
document the reason and remove the ID from both inference formats and the
approved scoring set before freezing. Freeze the same ordered list for A–D.

## Evaluation

Run the [notebook](../notebooks/tv1_evaluation.ipynb) with the environment
variable above or call the evaluator directly. For a 12-image A-only check:

```powershell
python -m chartlens.tv1.evaluate --configs A --limit 12 --answers "$root\v7\private\dev.answers.jsonl" --predictions "$root\runs\A_dev12\predictions.jsonl" --out "$root\v7\private\A_dev12.json"
```

For the full comparison omit `--limit`, select `--configs ABCD` and pass all
four prediction paths after `--predictions`. Duplicate, missing or unexpected
keys and pending labels halt scoring. A recorded failure is an incorrect answer.

The evaluator accepts both ID and timing conventions. It expects numbers in
the question's unit and never infers a percentage scale from the gold value.
For ambiguous separators the default decimal mark is a dot. Set
`--decimal-mark ","` for a declared comma-decimal source. For A, the legacy
parser may strip decimal commas. The evaluator rechecks a single numeric raw
reply, rejects unclear multi-number replies and reports affected IDs under
`normalized_direct_ids`. Failed or null predictions stay failed.
The evaluator never rewrites prediction logs.

Scores and MRE are fractions. The paired comparison deltas and 95% intervals
are in percentage points. Each default bootstrap run draws 5,000 samples
of whole tables with replacement, using seed 42. Inspect the A/B disagreement
IDs against the original traces for the qualitative analysis.
