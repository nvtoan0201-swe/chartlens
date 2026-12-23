import json
from decimal import Decimal

import pytest

from chartlens.evaluate import correct, evaluate, number, records, save
from chartlens.io import write_jsonl


@pytest.mark.parametrize("p,y,expected", [
    ("95", "100", True), ("105", "100", True), ("105.1", "100", False),
    ("-104", "-100", True), ("0", "0", True), ("0.0001", "0", False),
    ("6,51", "6.2", True), ("6,51001", "6.2", False), (None, "100", False),
])
def test_inclusive_boundary(p, y, expected):
    assert correct(number(p, ""), Decimal(y)) is expected


def test_unit_and_convention():
    assert number("1.234,5 USD", "USD") == Decimal("1234.5")
    assert number("6,2%", "%") == Decimal("6.2")
    assert number("0.062", "%") == Decimal("0.062")
    assert number("1.234", "") == Decimal("1.234")
    assert number("1.234", "", "vi") == 1234
    assert number(1.234, "", "vi") == Decimal("1.234")
    for invalid in (True, "NaN", float("inf"), "5 USD", "5,0,2", "four", "6.2%"):
        assert number(invalid, "m") is None


def fixture(tmp_path):
    gold = tmp_path / "answers.jsonl"
    results = tmp_path / "predictions.jsonl"
    answers = [dict(id=q, table_id=t, chart_type="bar", answer=y, unit="%", split="dev")
               for q, t, y in [("01", "x", 100), ("02", "x", 100), ("03", "y", 0)]]
    rows = []
    for a in answers:
        rows.append(dict(qid=a["id"], config="A", prediction=100, latency_s=0.25,
                         num_model_calls=1, num_tool_calls=0))
        p = {"01": None, "02": "invalid", "03": "0,0%"}[a["id"]]
        rows.append(dict(id=a["id"], config="B", prediction=p, latency_ms=50, model_calls=2,
                         tool_calls=1, status="failed" if p is None else "ok",
                         stop_reason="timeout" if p is None else "answered"))
    write_jsonl(gold, answers)
    write_jsonl(results, rows)
    return gold, results, rows


def test_paired_scores_and_intervals(tmp_path):
    gold, results, rows = fixture(tmp_path)
    report, details = evaluate(gold, [results], seed=42, configs="AB")
    summary = report["groups"]["overall"]
    a, b = [summary["scores"][k] for k in "AB"]
    assert a["micro"] == 2 / 3 and a["macro"] == b["macro"] == 0.5
    assert a["mre_n"] == 2 and b["mre"] is None and b["mre_n"] == 0
    assert b["missing"] == 2 and b["tool_use_rate"] == 1
    assert (a["mean_latency_ms"], b["mean_latency_ms"]) == (250, 50)
    assert report["A_vs_B"] == dict(both=0, neither=0, only_A=2, only_B=1)
    diff = summary["comparisons"]["B-A"]
    assert diff["micro"]["pp"] == pytest.approx(-100 / 3)
    assert diff["macro"] == {"pp": 0, "ci95_pp": [-100, 100]}
    write_jsonl(results, reversed(rows))
    assert evaluate(gold, [results], seed=42, configs="AB") == (report, details)
    save(tmp_path, report, details)
    assert json.loads((tmp_path / "scores.json").read_text(encoding="utf-8")) == report
    assert list(records(tmp_path / "per_question.jsonl")) == details


@pytest.mark.parametrize("issue", ["Missing", "Duplicate", "Unexpected", "Invalid JSON",
                                    "Inconsistent", "Invalid call counts", "Wrong split"])
def test_rejects_incomplete_or_corrupt_runs(tmp_path, issue):
    gold, results, rows = fixture(tmp_path)
    if issue == "Missing":
        rows.pop()
    elif issue == "Duplicate":
        rows.append(rows[0])
    elif issue == "Unexpected":
        rows[0]["qid"] = "1"
    elif issue == "Inconsistent":
        rows[1]["status"] = "ok"
    elif issue == "Invalid call counts":
        rows[0]["num_tool_calls"] = -1
    elif issue == "Wrong split":
        rows[0]["split"] = "test"
    write_jsonl(results, rows)
    if issue == "Invalid JSON":
        with results.open("a", encoding="utf-8") as stream:
            stream.write("{")
    with pytest.raises(ValueError, match=issue):
        evaluate(gold, [results], seed=42, configs="AB")
