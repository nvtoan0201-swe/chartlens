"""Summarize Agent C errors from a single predictions file without labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from chartlens.pipelines.agent import _invalid_constant
from chartlens.tv1.evaluate import read_rows

RETRYABLE = {"invalid_json", "invalid_action", "forbidden", "tool_error"}


def _rate(count, total):
    return {"count": count, "total": total, "rate": count / total if total else None}


def _reply_error(raw, status):
    # The agent rejects duplicate keys. They parse as JSON but violate our schema.
    try:
        json.loads(raw, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return "syntax"
    if status in ("invalid_json", "invalid_action"):
        return "schema"
    if status == "forbidden":
        return "forbidden"
    return None


def summarize(path):
    seen = set()
    stops, errors = Counter(), Counter()
    calls = replies = executions = failures = rejected = retries = retried_questions = 0
    for _, row in read_rows(path):
        qid = row.get("qid")
        if row.get("config") != "C" or not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f"Expected one C record per unique qid, got {qid!r}")
        seen.add(qid)
        stops[row["stop_reason"]] += 1
        turns = row["trace"]["turns"]
        if (not isinstance(turns, list) or type(row["num_model_calls"]) is not int
                or len(turns) != row["num_model_calls"]):
            raise ValueError(f"{qid}: model calls disagree with trace")
        calls += len(turns)
        tools = repairs = 0
        for index, turn in enumerate(turns):
            status = turn["status"]
            tool = turn.get("tool", {})
            ran = status in ("tool_ok", "tool_error")
            if (turn["executed"] is not ran or (tool and tool["executed"] is not ran)
                    or (ran and tool.get("name") not in ("crop", "zoom"))):
                raise ValueError(f"{qid}: inconsistent tool execution at turn {index + 1}")
            tools += ran
            rejected += bool(tool) and not ran
            failures += status == "tool_error"
            raw = turn.get("raw_output")
            if raw is not None:
                replies += 1
                error = _reply_error(raw, status)
                if error:
                    errors[error] += 1
            if index + 1 < len(turns) and status in RETRYABLE:
                repairs += 1
        if type(row["num_tool_calls"]) is not int or tools != row["num_tool_calls"]:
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
