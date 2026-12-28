"""Score paired V7 predictions, accepting both runner and V7 field names."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import sys
from statistics import mean

import numpy as np

from chartlens.config import load_config

from .answers import number, parse_answer
from .report import write_report
from .trace import audit_calls

CONFIGS = "ABCD"
INVALID_FAILURE_REASONS = {"", "answered", "ok", "success", "null", "none", "unknown", "failed"}


def correct(pred, gold):
    if pred is None or gold == 0:
        return pred == gold
    return abs(pred - gold) <= Decimal("0.05") * abs(gold)


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line, parse_float=Decimal)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{i}: expected JSON object")
            key = row.get("id", row.get("qid"))
            if type(key) not in (str, int) or not str(key).strip() or str(row.get("qid", key)) != str(key):
                raise ValueError(f"{path}:{i}: invalid or conflicting ID")
            yield str(key), row


def _validate_predictions(gold, records):
    """Check both saved logs and records passed directly to evaluate()."""
    split = dataset = None
    for qid, target in gold.items():
        if "split" in target:
            if target["split"] not in ("dev", "test") or split not in (None, target["split"]):
                raise ValueError(f"Invalid or mixed answer split for {qid}")
            split = target["split"]
        if "dataset" in target:
            name = target["dataset"]
            if not isinstance(name, str) or not name.strip() or dataset not in (None, name):
                raise ValueError(f"Invalid or mixed answer dataset for {qid}")
            dataset = name

    for (qid, config), row in records.items():
        if "prediction" not in row:
            raise ValueError(f"Missing prediction field for {qid}/{config}")
        if row["prediction"] is None:
            reason = row.get("stop_reason")
            if not isinstance(reason, str) or reason.strip().lower() in INVALID_FAILURE_REASONS:
                raise ValueError(f"Null prediction requires a failure stop_reason for {qid}/{config}")
            if row.get("status") == "ok":
                raise ValueError(f"Null prediction with status ok for {qid}/{config}")

        # Legacy runner logs omit both fields. Check explicit declarations before scoring.
        if "split" in row:
            if row["split"] not in ("dev", "test") or split not in (None, row["split"]):
                raise ValueError(f"Unexpected prediction split for {qid}/{config}: {row['split']!r}")
            split = row["split"]
        if "dataset" in row:
            if dataset is None:
                # The public labels omit dataset metadata. Use the project's canonical Hub ID.
                path = Path("configs/default.yaml")
                if not path.is_file():
                    path = Path(__file__).resolve().parents[3] / path
                dataset = load_config(path)["data"]["hub"]["repo_id"]
            if row["dataset"] != dataset:
                raise ValueError(f"Expected dataset {dataset!r} for {qid}/{config}, got {row['dataset']!r}")


def load_pairs(gold_path, paths, configs, limit=None):
    gold, records = {}, {}
    if not configs or len(set(configs)) != len(configs) or not set(configs) <= set(CONFIGS):
        raise ValueError("Select distinct configurations from ABCD")
    if limit is not None and limit <= 0:
        raise ValueError("Expected a positive limit")
    for qid, row in read_rows(gold_path):
        if limit is not None and len(gold) == limit:
            break
        if qid in gold or not row.get("table_id") or not row.get("chart_type"):
            raise ValueError(f"Invalid metadata or duplicate ID {qid}")
        if row.get("decision", "keep") not in ("keep", "corrected") or number(row.get("answer")) is None:
            raise ValueError(f"Unresolved gold for {qid}. Complete label review before scoring.")
        if row.get("split") == "test" and (limit is not None or not row.get("reviewer")):
            raise ValueError("Use the full reviewed test set from a frozen snapshot")
        if row.get("decision") == "corrected" and (
            not row.get("reviewer") or not row.get("second_reviewer") or not row.get("review_notes")
            or row["reviewer"].strip().casefold() == row["second_reviewer"].strip().casefold()
        ):
            raise ValueError(f"Unverified correction for {qid}")
        gold[qid] = row
    if not gold or (limit is not None and len(gold) != limit):
        raise ValueError("Insufficient gold records")
    for path in paths:
        for qid, row in read_rows(path):
            config = row["config"]
            if config not in set(configs) or qid not in gold:
                raise ValueError(f"Unexpected prediction {qid}/{config}")
            if (qid, config) in records:
                raise ValueError(f"Duplicate prediction {qid}/{config}")
            records[qid, config] = row
    missing = [(q, c) for q in gold for c in configs if (q, c) not in records]
    if missing:
        raise ValueError(f"Missing {len(missing)} prediction rows, starting with {missing[:3]}")
    _validate_predictions(gold, records)
    return gold, records


def average(items):
    valid = [x for x in items if x is not None]
    return float(mean(valid)) if valid else None


def summarize(rows):
    tables = defaultdict(list)
    for row in rows:
        tables[row["table_id"]].append(row["correct"])
    verified = [r for r in rows if r["tool_calls"] is not None]
    used = sum(r["tool_calls"] > 0 for r in verified)
    missing = sum(r["prediction"] is None for r in rows)
    table_scores = [mean(v) for v in tables.values()]
    return {
        "n": len(rows), "tables": len(tables),
        "correct_n": sum(r["correct"] for r in rows),
        "table_accuracy_sum": sum(table_scores),
        "micro_acc5": average(r["correct"] for r in rows),
        "macro_acc5": average(table_scores),
        "mre": average(r["relative_error"] for r in rows),
        "mre_n": sum(r["relative_error"] is not None for r in rows),
        "missing_n": missing, "missing_rate": missing / len(rows),
        "latency_n": sum(r["latency_ms"] is not None for r in rows),
        "mean_latency_ms": average(r["latency_ms"] for r in rows),
        "verified_n": len(verified),
        "mean_model_calls": average(r["model_calls"] for r in verified),
        "mean_tool_calls": average(r["tool_calls"] for r in verified),
        "tool_use_n": used, "tool_use_rate": used / len(verified) if verified else None,
    }


def paired_bootstrap(rows, left, right, draws, seed):
    """Draw entire tables, retaining paired answers and multiplicities."""
    groups = defaultdict(list)
    for qid, a in rows[left].items():
        b = rows[right][qid]
        groups[a["table_id"]].append(int(a["correct"]) - int(b["correct"]))
    sizes = np.array([len(v) for v in groups.values()])
    diffs = np.array([sum(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(groups), size=(draws, len(groups)))
    micro = diffs[ids].sum(axis=1) / sizes[ids].sum(axis=1)
    macro = (diffs / sizes)[ids].mean(axis=1)
    def interval(delta, samples):
        return {"delta_pp": float(100 * delta),
                "ci95_pp": np.percentile(samples * 100, [2.5, 97.5]).tolist()}
    return {"micro": interval(diffs.sum() / sizes.sum(), micro),
            "macro": interval((diffs / sizes).mean(), macro)}


def evaluate(gold, records, configs="ABCD", draws=5000, seed=42, decimal_mark=".", strict_trace=False):
    if draws <= 0:
        raise ValueError("Bootstrap draws must be positive")
    _validate_predictions(gold, records)
    by_config, report = {}, {}
    direct_normalizations = []
    issues = []
    for config in configs:
        items = by_config[config] = {}
        for qid, target in gold.items():
            rec = records[qid, config]
            y = number(target["answer"])
            unit = target.get("unit") or ""
            failed = rec.get("status") == "failed" or rec.get("stop_reason") not in (None, "answered")
            pred = None if failed else parse_answer(rec["prediction"], unit, decimal_mark)
            if config == "A" and pred is not None and rec.get("raw_output"):
                # Only A returns its numeric answer directly in raw_output.
                parsed = parse_answer(rec["raw_output"], unit, decimal_mark)
                if parsed != pred:
                    direct_normalizations.append(qid)
                    pred = parsed
            models, tools, issue = audit_calls(rec, config)
            if issue:
                if strict_trace:
                    raise ValueError(f"Trace check failed for {qid}/{config}: {issue}")
                issues.append({"id": qid, "config": config, "reason": issue})
            latency = rec.get("latency_ms")
            if latency is None and rec.get("latency_s") is not None:
                latency = rec["latency_s"] * 1000
            items[qid] = {
                "table_id": target["table_id"], "kind": target["chart_type"],
                "prediction": pred, "correct": correct(pred, y),
                "relative_error": abs((pred - y) / y) if pred is not None and y else None,
                "model_calls": models, "tool_calls": tools,
                "latency_ms": latency,
            }
        kinds = sorted({r["kind"] for r in items.values()})
        report[config] = {"overall": summarize(list(items.values())),
                          "by_type": {k: summarize([r for r in items.values() if r["kind"] == k])
                                      for k in kinds}}
    comparisons = {f"B-{c}": paired_bootstrap(by_config, "B", c, draws, seed)
                   for c in configs if c != "B" and "B" in configs}
    disagreements = {}
    if "A" in configs and "B" in configs:
        for left, right in (("A", "B"), ("B", "A")):
            disagreements[f"only_{left}_correct"] = [
                q for q in gold if by_config[left][q]["correct"] and not by_config[right][q]["correct"]]
    return {"metrics": report, "comparisons": comparisons, "disagreements_AB": disagreements,
            "trace_issues": issues,
            "scoring": {"decimal_mark": decimal_mark, "strict_trace": strict_trace},
            "normalized_direct_ids": direct_normalizations,
            "bootstrap": {"draws": draws, "seed": seed, "unit": "table_id"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--answers", type=Path)
    source.add_argument("--dev-from-hub", action="store_true", help="Score saved dev predictions with the pinned HF labels")
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--configs", default=CONFIGS)
    p.add_argument("--limit", type=int, help="First N questions in the dev handoff")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--decimal-mark", choices=[".", ","], default=".")
    p.add_argument("--strict-trace", action="store_true", help="Stop on any unverified call counts")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.dev_from_hub:
        from .hub import fetch_dev_answers
        args.answers = fetch_dev_answers()
    gold, records = load_pairs(args.answers, args.predictions, args.configs, args.limit)
    report = evaluate(gold, records, args.configs, args.draws, args.seed, args.decimal_mark, args.strict_trace)
    write_report(report, args.out)
    if report["trace_issues"]:
        print(f"Warning: {len(report['trace_issues'])} unverified rows excluded from call statistics. "
              "See trace_issues in the report.", file=sys.stderr)
    for name, summary in report["metrics"].items():
        print(name, summary["overall"])


if __name__ == "__main__":
    main()
