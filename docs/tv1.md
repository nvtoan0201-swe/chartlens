# TV1 · ChartBench-VI preparation and scoring

The TV1 code lives in `src/chartlens/tv1/`. The existing model, tool interfaces,
agent code and runner remain unchanged. See the
[team plan](LM05-Phan-cong-V7.pdf) and [experiment protocol](experiment.md).

## Use the shared Hugging Face dataset

The [public V7 R3 dataset](https://huggingface.co/datasets/hanggio2105/chartlens-vi)
can be downloaded without an account or token. The project pins the Hub
commit, both archive hashes and the dev label hash in `configs/default.yaml`. Install the dev
extra from the project root with `python -m pip install -e ".[dev]"`.
Use a checkout that contains `src/chartlens/tv1/hub.py`.

In a fresh [Colab notebook](../notebooks/chartlens_colab.ipynb) session, run
sections 1 and 3 to preview a dev image and question. The notebook clones
`main` by default. To try the scoring helper before it reaches main, select
`feature/data-evaluation-hien` in section 1. The default preview needs no Drive
mount or model server. For inference, run section 2 as well. It mounts Drive
to save predictions. Section 6 downloads test separately and stays disabled
until the team freezes its settings.

Use one release for all four configurations. This release has 60 dev and
300 test examples, including ID `3699`. Its IDs, questions and rendered images
differ from the 60/299 release in Git commit `c81ea15`. Never combine the two
sets of predictions, even for matching IDs. The notebook keeps this release's
outputs under `runs/v7-r3-reviewed/`.

For local use, run the same helper as Colab.

```python
from chartlens.schema import load_samples
from chartlens.tv1.hub import fetch_split

dev = fetch_split("dev")
samples = load_samples(dev / "questions.runner.jsonl", dev / "images", "dev")
print(len(samples), samples[0].qid)
```

The Hub client caches the selected ZIP. The helper validates its SHA-256,
the question formats and the image list before unpacking to the ignored
cache under `data/tv1/`. Unchanged images are reused. Use the returned
directory for the runner's `data.questions` and `data.image_root` overrides.
Existing local input paths still work without contacting the Hub.

## Score dev predictions

Use section 5.1 in Colab after saving predictions for A, D or both. No
Hugging Face login or manual download is needed. For local scoring from
the project root, use the flag below with the matching prediction paths.

```bash
python -m chartlens.tv1.evaluate --dev-from-hub --configs AD --predictions runs/A_dev/predictions.jsonl runs/D_dev/predictions.jsonl --out results/AD_dev.json
```

For a 12- or 30-image pilot, pass `--limit 12` or `--limit 30` and supply
predictions for exactly that prefix. To score an existing file offline,
use `--answers path/to/dev.answers.jsonl` instead of `--dev-from-hub`.

To fetch only the labels, run `python -m chartlens.tv1.hub --dev-answers`
or call the Python helper. It returns a verified path in the Hub cache.

```python
from chartlens.tv1.hub import fetch_dev_answers
from chartlens.tv1.evaluate import read_rows

path = fetch_dev_answers()
by_id = dict(read_rows(path))
print(len(by_id))  # 60
```

The [public scoring file](https://huggingface.co/datasets/hanggio2105/chartlens-vi/blob/main/dev.answers.jsonl)
has one row per dev question in the same order. Match `id` to the prediction's
`qid`. It includes only `id`, `split`, `answer` (decimal string), `unit`,
`table_id` and `chart_type`. Keep it separate from prompts, tools and
inference inputs. The private snapshot retains the review and provenance
fields. There is no public test answer file.

## Publish a reviewed release (TV1 only)

Use a new repository under a Hugging Face account or organization. Sign in
with write access and set `CHARTLENS_DATASET` to the full dataset ID
(`owner/dataset-name`). Set `CHARTBENCH_ROOT` to the local parent
directory of the reviewed release. Then run the following from PowerShell.

```powershell
python -m chartlens.tv1.publish_hub --snapshot "$env:CHARTBENCH_ROOT\v7-r3-reviewed" --repo-id $env:CHARTLENS_DATASET
```

The publisher checks the snapshot and the two archive hashes, creates
a private dataset by default, and uploads only a dataset card, `dev.zip`
and `test.zip`. It downloads both packages again at the new commit for
verification. To reproduce the public dev handoff on a new repository,
add `--include-dev-answers`. This exports the six fields above and requires
the approved `data.hub.dev.answers_sha256` and exact dev ID order. Never
upload the parent folder or any private scoring files.
Set `data.hub.repo_id`, `data.hub.revision` and `data.hub.public` in
`configs/default.yaml` to match the verified release. For a private dataset,
each reader needs their own access and login. Never share an upload token.
The optional `CHARTLENS_DATASET` override selects a mirror's default revision.
The same two archive checksums are required on mirrors.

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

### Numeric answers

All four configurations use the same parser for `prediction`. Bare numbers
use the question unit. The parser accepts a single quantity or an explicit
final answer such as “Đáp án là 6,2%”. It rejects incompatible units and
ambiguous alternatives. It converts explicit scales with a matching base
unit, for example 6200 people to 6.2 thousand people. For percentage questions
a bare 0.062 stays 0.062. An explicitly identified ratio such as
“0,062 dạng tỷ lệ” becomes 6.2. Neither conversion uses the expected answer.
For ambiguous separators the default decimal mark is a dot. Set
`--decimal-mark ","` for a declared comma-decimal source.

For A, the legacy parser may strip decimal commas. The evaluator rechecks
the raw direct answer and records affected IDs under `normalized_direct_ids`.
Failed or null predictions stay failed. D's keyword JSON never supplies
the prediction. The evaluator leaves all input logs unchanged.

### Call audit

The evaluator accepts both `model_calls` / `tool_calls` and the runner's
`num_model_calls` / `num_tool_calls`. Each must be a nonnegative integer.
It checks them against the trace for each ID and configuration. In current
A logs the raw reply documents one model call. For legacy D, the evaluator
uses the recorded steps and stop reason. A tool that ran and raised an
error counts as one execution, including when D stopped at that step.

For B/C, agree on one of these trace shapes with TV4 before the first dev
run. A/D may also use explicit events. These examples describe the formats
understood by the evaluator.

```json
{"events":[{"type":"model"},{"type":"tool","name":"crop","executed":true},{"type":"model"}]}
```

```json
{"turns":[{"raw_output":"...","tool":{"name":"read_text","executed":false}},{"raw_output":"..."}]}
```

A list of entries directly under `trace` also works. Record each model call
including repairs, and mark every tool request with a boolean `executed`.
Rejected requests have `executed: false`. C can only execute crop and zoom.
An unsupported, incomplete or inconsistent trace goes into `trace_issues`.
The default diagnostic run excludes those rows from call means and tool
use only. All questions remain in accuracy and missing-answer counts.
`verified_n` gives the denominator for call statistics.
Use `--strict-trace` to stop at the first issue before writing a final
report. The notebook enables this check on test by default. Reconcile gaps
with the run owner and preserve valid failures.

### Result files

Both the CLI and notebook export the following files for an output named
`scores.json`. Keep files listing individual test IDs with TV1.

| File | Contents |
| --- | --- |
| `scores.json` | Scores, bootstrap settings, A/B disagreements, normalization and trace issues |
| `scores.metrics.csv` | Overall and per-chart metrics with image and table counts, sums and denominators |
| `scores.comparisons.csv` | Paired Micro and Macro differences and both endpoints of each 95% interval |
| `scores.trace.csv` | ID, configuration and reason for every unverified row |
| `scores.tex` | English accuracy, cost and paired comparison tables for `\input{scores.tex}` |

The CSV files leave undefined values empty. LaTeX uses N/A. The accuracy
table shows correct images over eligible images and the table count for
Macro. The CSV also includes `table_accuracy_sum`, the sum of per-table
accuracies before division by `tables`.

Scores and MRE are fractions in JSON and CSV and percentages in LaTeX.
The paired comparison deltas and 95% intervals
are in percentage points. Each default bootstrap run draws 5,000 samples
of whole tables with replacement, using seed 42. Inspect the A/B disagreement
IDs against the original traces for the qualitative analysis.
