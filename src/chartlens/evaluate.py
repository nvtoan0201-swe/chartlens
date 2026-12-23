"""Offline evaluation of paired ChartLens runs. Keep the outputs private."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean

import numpy as np

from chartlens.config import load_config
from chartlens.io import write_jsonl


def records(path):
    """Unlike resumable inference, scoring must not skip malformed rows."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_no}")
            yield row


def number(value, unit, convention="decimal"):
    """JSON numbers are unambiguous. Text may use a decimal comma and a unit."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip().replace("−", "-")
        if unit and text.endswith(unit):
            text = text[:-len(unit)].rstrip()
        if "," in text or convention == "vi":
            if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
                text = text.replace(".", "")
            elif "." in text:
                return None
            text = text.replace(",", ".")
    else:
        text = str(value)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return None
    if not math.isfinite(float(text)):
        return None
    return Decimal(text)


def correct(prediction, gold):
    return prediction is not None and abs(prediction - gold) <= Decimal("0.05") * abs(gold)


def normalize(row, unit, convention):
    v7 = "id" in row
    if v7:
        if row.get("status") not in ("ok", "failed"):
            raise ValueError("Expected V7 status ok or failed")
        if (row["status"] == "failed") != (row["prediction"] is None):
            raise ValueError("Inconsistent status and prediction")
    if row["prediction"] is None and not row.get("stop_reason"):
        raise ValueError("Null prediction requires a stop reason")
    latency = row["latency_ms"] if v7 else row["latency_s"]
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("Invalid latency")
    calls = [row[k if v7 else "num_" + k] for k in ("model_calls", "tool_calls")]
    if any(type(n) is not int or n < 0 for n in calls):
        raise ValueError("Invalid call counts")
    return dict(prediction=number(row["prediction"], unit, convention),
                latency_ms=latency if v7 else latency * 1000,
                model_calls=calls[0], tool_calls=calls[1], stop_reason=row.get("stop_reason"))


def reconcile(answers, predictions, configs, convention):
    gold, seen = {}, {}
    for row in records(answers):
        key = row["id"]
        if not isinstance(key, str) or not key or key in gold:
            raise ValueError(f"Invalid or duplicate answer ID: {key}")
        value = number(row["answer"], row["unit"])
        if value is None or not row["table_id"] or not row["chart_type"]:
            raise ValueError(f"Invalid answer metadata: {key}")
        gold[key] = dict(row, value=value)
    if not gold or len({r["split"] for r in gold.values()}) != 1:
        raise ValueError("Expected one nonempty answer split")
    for path in predictions:
        for row in records(path):
            key, config = row.get("id", row.get("qid")), row["config"]
            if key not in gold or config not in configs or row.get("qid", key) != key:
                raise ValueError(f"Unexpected ID or configuration: {key}, {config}")
            if row.get("split", gold[key]["split"]) != gold[key]["split"]:
                raise ValueError(f"Wrong split: {key}")
            if (key, config) in seen:
                raise ValueError(f"Duplicate prediction: {key}, {config}")
            item = normalize(row, gold[key]["unit"], convention)
            item["correct"] = correct(item["prediction"], gold[key]["value"])
            seen[key, config] = item
    missing = [(key, c) for key in gold for c in configs if (key, c) not in seen]
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions, e.g. {missing[:3]}")
    return gold, seen


def summarize(keys, gold, seen, configs, draws, rng):
    tables = sorted({gold[k]["table_id"] for k in keys})
    index = {t: i for i, t in enumerate(tables)}
    assignment = [index[gold[k]["table_id"]] for k in keys]
    sizes = np.bincount(assignment)
    counts, scores = {}, {}
    for config in configs:
        rows = [seen[k, config] for k in keys]
        hits = np.bincount(assignment, weights=[r["correct"] for r in rows])
        counts[config] = hits
        errors = []
        for key, row in zip(keys, rows, strict=True):
            y, p = gold[key]["value"], row["prediction"]
            if y != 0 and p is not None:
                errors.append(abs(p - y) / abs(y))
        used = sum(r["tool_calls"] > 0 for r in rows)
        invalid = sum(r["prediction"] is None for r in rows)
        scores[config] = dict(
            correct=int(hits.sum()), micro=float(hits.sum() / len(rows)),
            macro=float((hits / sizes).mean()), mre=float(mean(errors)) if errors else None,
            mre_n=len(errors), missing=invalid, missing_rate=invalid / len(rows),
            tool_users=used, tool_use_rate=used / len(rows),
            **{"mean_" + k: mean(r[k] for r in rows) for k in ("latency_ms", "tool_calls", "model_calls")},
        )

    comparisons = {}
    if "B" in configs and len(configs) > 1:
        # Each draw uses the same table indices for all configurations. Repeats count.
        sample = rng.integers(len(tables), size=(draws, len(tables)))
        for config in configs:
            if config == "B":
                continue
            delta = counts["B"] - counts[config]
            micro = delta[sample].sum(axis=1) / sizes[sample].sum(axis=1)
            macro = (delta / sizes)[sample].mean(axis=1)
            comparisons["B-" + config] = {
                metric: dict(pp=100 * (scores["B"][metric] - scores[config][metric]),
                             ci95_pp=np.percentile(values * 100, [2.5, 97.5]).tolist())
                for metric, values in [("micro", micro), ("macro", macro)]
            }
    return dict(n=len(keys), tables=len(tables), scores=scores, comparisons=comparisons)


def evaluate(answers, predictions, *, seed, draws=2000, configs="ABCD", convention="decimal"):
    if not configs or not set(configs) <= set("ABCD") or len(set(configs)) != len(configs):
        raise ValueError("Use unique configuration letters A-D")
    if draws <= 0 or convention not in ("decimal", "vi"):
        raise ValueError("Invalid bootstrap count or number convention")
    gold, seen = reconcile(answers, predictions, configs, convention)
    rng = np.random.default_rng(seed)
    groups = {"overall": sorted(gold)}
    for key in sorted(gold):
        groups.setdefault(gold[key]["chart_type"], []).append(key)
    report = dict(split=next(iter(gold.values()))["split"], seed=seed, bootstrap_draws=draws,
                  convention=convention, configs=configs)
    report["groups"] = {name: summarize(keys, gold, seen, configs, draws, rng)
                        for name, keys in groups.items()}
    details = []
    outcomes = Counter()
    for key in sorted(gold):
        row = {k: gold[key][k] for k in ("id", "table_id", "chart_type", "unit", "answer")}
        for c in configs:
            item = seen[key, c]
            p = item["prediction"]
            row[c] = dict(item, prediction=None if p is None else str(p))
        if "A" in configs and "B" in configs:
            a, b = row["A"]["correct"], row["B"]["correct"]
            row["outcome"] = ("both" if b else "only_A") if a else ("only_B" if b else "neither")
            outcomes[row["outcome"]] += 1
        details.append(row)
    if outcomes:
        report["A_vs_B"] = {k: outcomes[k] for k in ("both", "only_A", "only_B", "neither")}
    return report, details


def save(output, report, details):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_jsonl(output / "per_question.jsonl", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--configs", default="ABCD")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--convention", choices=["decimal", "vi"], default="decimal")
    args = parser.parse_args()
    result, rows = evaluate(args.answers, args.predictions, seed=load_config(args.config)["seed"],
                            configs=args.configs, draws=args.draws, convention=args.convention)
    save(args.output, result, rows)
    print(json.dumps(result["groups"]["overall"], indent=2))
