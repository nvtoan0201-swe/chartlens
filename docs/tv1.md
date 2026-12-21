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
$env:CHARTBENCH_BUILD = 'v7-r3'
$root = $env:CHARTBENCH_ROOT
$build = $env:CHARTBENCH_BUILD
$draft = Join-Path $root $build
python -m chartlens.tv1.fetch --source "$root\source"
python -m chartlens.tv1.prepare --source "$root\source" --out $draft --sample-2754 illustration --seed 42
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

For the second draft, the category axis follows the plotted ticks when the
source caption names the legend or another dimension. Single-series plots
with year ticks and incompatible titles use neutral headings. These do not
imply that monthly figures are annual totals. Compare the literal and revised
wording under **Caption changes**. All variants of one table use the same
captions. The source values, scales, printed numbers and cell targets stay
fixed. Explicit scales such as thousands of USD also appear in questions.
Keep prediction logs separate by build even when the IDs match.

The third draft follows top-to-bottom category and series order for the
unannotated horizontal test plots. Horizontal dev and annotated test plots
start at the bottom. The source PNGs supply the single-series legend keys
missing from the test tables. These keys appear only on the corresponding
unannotated images and do not change the table IDs or question targets.
The glossary distinguishes visitors from visits and book genres from subjects.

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
python -m chartlens.run --pipeline A --split dev --limit 12 --run-name A_dev12 --set "data.questions=$draft\dev\questions.runner.jsonl" "data.image_root=$draft\dev\images" "run.output_dir=$root\runs\$build"
```

`questions.jsonl` contains only `id`, `image` and `question` as specified by V7.
`questions.runner.jsonl` uses `qid`, `image`, `question` and `split` for the
current loader. Both refer to the same files and neither contains an answer,
unit, chart type or table ID. Keep the prefixes and leading zeros in IDs.

## Label review before test

Automated checks are provisional. Inspect both plots, the linked source
table, the original QA and the translated question. Axis checks are
heuristics. An empty layout warning list does not replace visual inspection.

Preserve the raw inputs. Compare each source label with the exact target cell.
A mismatch that matches one-decimal half-up rounding retains the original
label. A tie matching only floating-point formatting is marked for review.
Check the source convention before deciding. No label is changed automatically.

The draft compares both one-place conventions across all 300 test questions.
Float formatting reproduces 300 source labels and decimal half-up reproduces
298. This observation alone cannot establish how the source was generated.
The two ties share one table and require a recorded decision. The reviewer
also checks every case where the exact table reading falls outside the
original label's Acc@5% interval. Record that effect in the audit even
when the source rounding is valid. Keep the scoring threshold unchanged.

1. Open `private/review.html` locally. Enter the TV1 reviewer name and
   inspect **Pending labels** and **Caption changes** first. Use **All**
   to cover the rest. Both splits require review before final export.
2. Choose **Keep source** after checking an item. Record evidence for ties
   and any flagged layout. Choose **Correct** only after an independent
   review, then give the second reviewer's name, rationale and new number
   using a decimal point. Choose **Exclude** with a reason for unresolved
   cases. Never base these choices on model performance.
3. **Save decisions** downloads a private JSON file. Use **Resume from file**
   to continue on the same build. Changes are held in memory until saved.
4. Use the saved file to create a separate snapshot before test inference.
   Set the decision path below to the file saved by the browser.

```powershell
$decisions = Join-Path $HOME 'Downloads\tv1-decisions.json'
python -m chartlens.tv1.freeze --draft $draft --decisions $decisions --out "$root\v7-frozen"
```

The command validates IDs, image hashes and review decisions before export.
It writes inference-only `dev.zip` and `test.zip`. Excluded examples remain
in the private audit. The private inventory gives final counts by chart type,
tables and expected A–D rows. Keep the full snapshot with its SHA-256 manifest
for the notebook. Set `CHARTBENCH_BUILD` to `v7-frozen` when opening it.
Use the same test package for all four configurations.

## Evaluation

Run the [notebook](../notebooks/tv1_evaluation.ipynb) with the environment
variables above or call the evaluator directly. To check A on 12 dev images,
run this command against the draft.

```powershell
python -m chartlens.tv1.evaluate --configs A --limit 12 --answers "$draft\private\dev.answers.jsonl" --predictions "$root\runs\$build\A_dev12\predictions.jsonl" --out "$root\results\$build\A_dev12.json"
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
