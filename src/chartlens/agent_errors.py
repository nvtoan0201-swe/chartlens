"""Summarize one B or C predictions file without labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from chartlens.pipelines.agent import _invalid_constant
from chartlens.pipelines.vision import FIELDS
from chartlens.tv1.evaluate import read_rows
from chartlens.tv1.trace import audit_calls

RETRYABLE = {"invalid_json", "invalid_action", "forbidden", "tool_error"}


def _rate(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def _invalid_syntax(raw):
    try:
        json.loads(raw, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return True
    return False


def summarize(path):
    seen = set()
    config = None
    stops, errors = Counter(), Counter()
    calls = replies = executions = failures = rejected = retries = retried_questions = 0
    for _, row in read_rows(path):
        qid = row.get("qid")
        if config is None:
            config = row.get("config")
        if config not in ("B", "C") or row.get("config") != config:
            raise ValueError("Expected one pipeline per file, either B or C")
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f"Expected one record per unique qid, got {qid!r}")
        seen.add(qid)
        stops[row["stop_reason"]] += 1
        if (row["stop_reason"] == "input_error" and row.get("error")
                and row.get("trace") == {"stage": "load_image", "turns": []}
                and row["prediction"] is None and row["num_model_calls"] == row["num_tool_calls"] == 0):
            continue  # TV1 cannot audit an empty trace. Keep the failure in the denominator.
        models, executions_in_row, issue = audit_calls(row, config)
        if issue:
            raise ValueError(f"{qid}: {issue}")
        turns = row["trace"]["turns"]
        if len(turns) != models:
            raise ValueError(f"{qid}: expected one model call per turn")
        calls += models
        tools = repairs = 0
        for index, turn in enumerate(turns):
            status = turn["status"]
            tool = turn.get("tool", {})
            ran = status in ("tool_ok", "tool_error")
            allowed = tool.get("name") in ("crop", "zoom") or (config == "B" and tool.get("name") in FIELDS)
            if (turn["executed"] is not ran or (tool and tool["executed"] is not ran)
                    or (ran and not allowed)):
                raise ValueError(f"{qid}: inconsistent tool execution at turn {index + 1}")
            tools += ran
            rejected += bool(tool) and not ran
            failures += status == "tool_error"
            raw = turn.get("raw_output")
            if raw is not None:
                replies += 1
                errors["json_rejections"] += status == "invalid_json"
                errors["normalized_trailing_period"] += turn.get("normalization") == "trailing_period"
                # Raw syntax and action validation can both fail on the same reply.
                syntax = _invalid_syntax(raw)
                errors["syntax"] += syntax
                errors["forbidden"] += status == "forbidden"
                # Duplicate keys parse as JSON but violate the command schema.
                errors["schema"] += status == "invalid_action" or (status == "invalid_json" and not syntax)
            if index + 1 < len(turns) and status in RETRYABLE:
                repairs += 1
        if tools != executions_in_row:
            raise ValueError(f"{qid}: tool calls disagree with trace")
        executions += tools
        retries += repairs
        retried_questions += repairs > 0
    if not seen:
        raise ValueError("No predictions to summarize")
    return {
        "questions": len(seen), "stop_reasons": dict(stops),
        "model_calls": calls, "calls_without_reply": calls - replies,
        "invalid_json": _rate(errors["syntax"], replies),
        "json_rejections": _rate(errors["json_rejections"], replies),
        "normalized_trailing_period": _rate(errors["normalized_trailing_period"], replies),
        "invalid_fields": _rate(errors["schema"], replies),
        "forbidden_actions": _rate(errors["forbidden"], replies),
        "rejected_tool_requests": rejected,
        "tool_failures": _rate(failures, executions),
        "retry_turns": retries, "questions_with_retries": _rate(retried_questions, len(seen)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args(argv)
    try:
        report = summarize(args.predictions)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
