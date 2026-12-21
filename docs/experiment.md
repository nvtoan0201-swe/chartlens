# V7 experiment protocol

This checklist follows pages 1–2 and 7–9 of the [V7 plan](LM05-Phan-cong-V7.pdf).
Use it with the [V7 scope](requirements.md) and
[integration guide](interfaces.md). The [README](../README.md#how-to-run)
lists the commands supported by this checkout.

## 1. Prepare and audit the data

Target 10 dev images from train and 50 test images for each of the
[six chart types](../data/README.md#v7-sampling-plan). This gives 60 dev
and up to 300 test images. Each eligible image has one numeric question.

1. Inspect the source tables, images, metadata and numeric questions in
   `QA.json`. Check test IDs against `test.jsonl`. A train index can omit
   numeric questions present in the individual QA files.
2. Build `table_id` from normalized categories, series and values before
   translation. Ignore orientation and printed labels. Review suspected
   duplicates and verify that no table crosses the dev/test boundary.
3. Translate each table's labels consistently across variants. Check each
   question against its target cell. Redraw with the source values, series
   order, orientation, units and printed-label presence. Fix rendering styles
   and seed on dev. Inspect Vietnamese glyphs, clipping and overlaps.
4. Compare every source answer against its table cell, including units and
   rounding. Preserve the original files. Require a second reviewer for a
   correction. Exclude unresolved cases with reasons before viewing predictions.
   In `label_audit.csv`, record ID, table, cell, unit, table value, original
   answer, scoring answer, discrepancy, evidence and reviewer.
5. Check sample 2754 and its table variants. If any were used for tuning,
   exclude the entire table from the main evaluation. Report the final
   image and table counts by chart type, including corrections and exclusions.

## 2. Integrate on dev and freeze the setup

| Stage | Check before proceeding |
| --- | --- |
| 12 images, two per type | Verify single-image and multi-image model calls, tool coordinates and output parsing. With all four configurations integrated, expect 48 rows. |
| 30 images, five per type | Check 120 rows, latency, server VRAM, failures, annotated images and call counts. Verify C never executes a specialized tool. |
| 60 dev images | Review all dev examples. Check cases with clear, missing and ambiguous labels. Verify B and D give identical tool results for identical inputs. Rerun affected dev cases after fixes. |

Before test, record the code commit, dataset IDs, audited labels, model
checkpoint, library versions, GPU, precision, image settings, greedy decoding,
prompts, agent budgets, retry policy, tool thresholds, parser, seed and scoring
rules. Pin `model.revision` in the [configuration](../configs/default.yaml)
to a specific checkpoint. The development default `main` can change.

## 3. Run and reconcile predictions

TV2 runs A and D. TV4 runs B and C on the same frozen list. For **N** eligible
IDs, expect **4 × N** distinct `(id, config)` pairs. With 300 images this is
1,200 prediction rows. Each row may involve several model calls.

- Use separate run directories for each configuration and split. Resume only
  an unchanged setup. The runner checks model settings and seed, so verify
  the input list, prompt and code version separately.
- Check each set of IDs against the frozen list. Investigate missing, extra
  or duplicate keys. Recover missing rows after infrastructure interruptions.
  Retain valid failure records, including timeouts, for scoring.
- If the setup changes after freezing, document the change, use a fresh run
  name and rerun every affected configuration. Avoid selective reruns.

## 4. Score and explain the results

Normalize to the question's unit. Use the source's declared convention for
ambiguous separators. For example, Vietnamese `1.234,5` means `1234.5`.
Convert a ratio to a percentage only when supported by the scale. Preserve
signs and full precision through scoring.

| Metric | Rule |
| --- | --- |
| Acc@5% | A numeric prediction p is correct when `abs(p - y) <= 0.05 * abs(y)` for gold y. Only zero matches zero. Null or invalid answers count as incorrect. |
| Micro Acc@5% | Correct images divided by all eligible images. |
| Macro Acc@5% | Compute accuracy within each `table_id`, then average across tables with equal weight. |
| MRE | Mean of `abs(p - y) / abs(y)` for valid numeric predictions with nonzero gold. Report the sample count. |

Check the inclusive boundary. For gold 100, accept 95 and 105 and reject
105.1. For gold −100, accept −104. Report A–D overall and by chart type.
Report B − A, B − C and B − D in percentage points. For paired 95% bootstrap
intervals, resample tables with replacement, carrying every image and all
four predictions together. Preserve repeated draws of the same table.

Report mean latency, model/tool calls, tool-use rate and missing-answer rate.
Use equivalent server load when comparing latency. For JSON errors, count
malformed replies over all replies requiring JSON, including retries. Report
schema errors separately. Divide failed tool executions by executed calls.
Show counts with denominators and mark zero denominators as unavailable.

Inspect cases where only A or only B was correct. Use traces and marked images
to locate the first error. Distinguish wrong bar selection from execution
errors. Report how often D switched to interpolation and how often B retried.
Discuss changes to rendering and question content when interpreting results.
These runs alone cannot isolate the effect of translation or establish a
direct score comparison with the reference paper.
