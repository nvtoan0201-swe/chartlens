"""Score paired V7 predictions, accepting both runner and V7 field names."""

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np

CONFIGS = "ABCD"


def number(raw, decimal_mark="."):
    """Accept one finite number in question units. Never infer scale from gold."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip().replace("−", "-").removesuffix("%").strip()
        if decimal_mark not in (".", ","):
            raise ValueError("Expected a dot or comma decimal separator")
        for mark in (decimal_mark, "," if decimal_mark == "." else "."):
            group = "," if mark == "." else "."
            sep = re.escape(group)
            point = re.escape(mark)
            integer = rf"(?:[1-9]\d{{0,2}}(?:{sep}\d{{3}})+|\d+)"
            if re.fullmatch(rf"[+-]?(?:{integer}(?:{point}\d+)?|{point}\d+)(?:[eE][+-]?\d+)?", text):
                raw = text.replace(group, "").replace(mark, ".")
                break
        else:
            return None
    try:
        result = Decimal(str(raw))
    except InvalidOperation:
        return None
    return result if result.is_finite() and math.isfinite(float(result)) else None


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
            if "prediction" not in row:
                raise ValueError(f"Missing prediction field for {qid}/{config}")
            records[qid, config] = row
    missing = [(q, c) for q in gold for c in configs if (q, c) not in records]
    if missing:
        raise ValueError(f"Missing {len(missing)} prediction rows, starting with {missing[:3]}")
    return gold, records


def average(items):
    valid = [x for x in items if x is not None]
    return float(mean(valid)) if valid else None


def summarize(rows):
    tables = defaultdict(list)
    for row in rows:
        tables[row["table_id"]].append(row["correct"])
    return {
        "n": len(rows), "tables": len(tables),
        "micro_acc5": average(r["correct"] for r in rows),
        "macro_acc5": average(mean(v) for v in tables.values()),
        "mre": average(r["relative_error"] for r in rows),
        "mre_n": sum(r["relative_error"] is not None for r in rows),
        "missing_rate": average(r["prediction"] is None for r in rows),
        "mean_latency_ms": average(r["latency_ms"] for r in rows),
        "mean_model_calls": average(r["model_calls"] for r in rows),
        "mean_tool_calls": average(r["tool_calls"] for r in rows),
        "tool_use_rate": average(r["tool_calls"] > 0 for r in rows if r["tool_calls"] is not None),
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


def evaluate(gold, records, configs="ABCD", draws=5000, seed=42, decimal_mark="."):
    if draws <= 0:
        raise ValueError("Bootstrap draws must be positive")
    by_config, report = {}, {}
    direct_normalizations = []
    for config in configs:
        items = by_config[config] = {}
        for qid, target in gold.items():
            rec = records[qid, config]
            y = number(target["answer"])
            pred = number(rec["prediction"], decimal_mark)
            if rec.get("status") == "failed" or rec.get("stop_reason") not in (None, "answered"):
                pred = None
            elif config == "A" and pred is not None and rec.get("raw_output"):
                # A returns a direct answer. The legacy runner strips decimal commas.
                # D's raw response is keyword JSON and must never supply a prediction.
                raw = str(rec["raw_output"]).strip().rstrip(".")
                parsed = number(raw, decimal_mark)
                if parsed is None and len(re.findall(r"\d+(?:[.,]\d+)*", raw)) > 1:
                    final = re.search(r"\b(?:answer|is|đáp án|là)\b\s*[:=]?\s*(\S+)$", raw, re.I)
                    parsed = number(final[1], decimal_mark) if final else None
                elif parsed is None:
                    parsed = pred
                if parsed != pred:
                    direct_normalizations.append(qid)
                    pred = parsed
            latency = rec.get("latency_ms")
            if latency is None and rec.get("latency_s") is not None:
                latency = rec["latency_s"] * 1000
            items[qid] = {
                "table_id": target["table_id"], "kind": target["chart_type"],
                "prediction": pred, "correct": correct(pred, y),
                "relative_error": abs((pred - y) / y) if pred is not None and y else None,
                "model_calls": rec.get("model_calls", rec.get("num_model_calls")),
                "tool_calls": rec.get("tool_calls", rec.get("num_tool_calls")),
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
            "normalized_direct_ids": direct_normalizations,
            "bootstrap": {"draws": draws, "seed": seed, "unit": "table_id"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--configs", default=CONFIGS)
    p.add_argument("--limit", type=int, help="First N questions in the dev handoff")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--decimal-mark", choices=[".", ","], default=".")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gold, records = load_pairs(args.answers, args.predictions, args.configs, args.limit)
    report = evaluate(gold, records, args.configs, args.draws, args.seed, args.decimal_mark)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, summary in report["metrics"].items():
        print(name, summary["overall"])


if __name__ == "__main__":
    main()
