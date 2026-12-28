"""V7 scorer integration checks with synthetic questions and traces."""

import csv
from decimal import Decimal
import json
from pathlib import Path
import sys

import pytest

from chartlens.config import load_config
from chartlens.model.parsing import parse_number
from chartlens.tv1.answers import parse_answer
from chartlens.tv1.evaluate import evaluate, load_pairs, main
from chartlens.tv1.report import write_report
from chartlens.tv1.trace import audit_calls


@pytest.mark.parametrize("text,unit,value", [
    ("Đáp án là 6,2%", "%", "6.2"),
    ("6,2 phần trăm.", "%", "6.2"),
    ("Năm 2019, đáp án là **6,2%**.", "%", "6.2"),
    ("Kết quả cuối cùng: −1.234,5 USD", "USD", "-1234.5"),
    ("Giá trị là âm 2,5 triệu người", "nghìn người", "-2500"),
    ("Số lượng là 3 000 người", "người", None),
    ("6.200 người", "nghìn người", "0.0062"),
    ("6200 người", "nghìn người", "6.2"),
    ("8,25/10", "thang 10", "8.25"),
    ("8,25/100", "thang 10", None),
    ("1.500,50 USD", "nghìn USD", "1.50050"),
    ("1,5 nghìn đô la Mỹ", "USD", "1500"),
    ("0,062", "%", "0.062"),
    ("0,062 dạng tỷ lệ", "%", "6.2"),
    ("0,062 tỷ lệ", "%", "6.2"),
    ("6,2 USD", "%", None),
    ("6,2%", "người", None),
    ("2,5 hoặc 6,2 phần trăm", "%", None),
    ("2,5 hoặc 6,2. Đáp án: 6,2 phần trăm", "%", "6.2"),
    ("1,2,3", "%", None),
    ("- 3,4 °C", "°C", "-3.4"),
    ("1e-2", "người", "0.01"),
])
def test_quantity(text, unit, value):
    assert parse_answer(text, unit) == (Decimal(value) if value else None)


def test_decimal_convention_applies_before_scale_conversion():
    assert parse_answer("6.200 người", "nghìn người", ",") == Decimal("6.2")


def label():
    return dict(table_id="t", chart_type="vertical_single", answer="6.2", unit="%")


@pytest.mark.parametrize("fields,issue", [
    ({}, "stop_reason"),
    (dict(stop_reason=None), "stop_reason"),
    (dict(stop_reason="  "), "stop_reason"),
    (dict(stop_reason=42), "stop_reason"),
    (dict(stop_reason=" Answered "), "stop_reason"),
    (dict(stop_reason="unknown"), "stop_reason"),
    (dict(status="failed", stop_reason="failed"), "stop_reason"),
    (dict(status="ok", stop_reason="timeout"), "status"),
    (dict(prediction=6.2, split="test"), "split"),
    (dict(prediction=6.2, split=None), "split"),
    (dict(prediction=6.2, dataset="other/release"), "dataset"),
])
def test_invalid_predictions_stop_loading_and_scoring(tmp_path, fields, issue):
    target = dict(label(), id="01", split="dev")
    row = dict(qid="01", config="A", prediction=None)
    row.update(fields)
    answers, preds = tmp_path / "answers.jsonl", tmp_path / "preds.jsonl"
    answers.write_text(json.dumps(target), encoding="utf8")
    preds.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match=issue + ".*01/A"):
        load_pairs(answers, [preds], "A")
    with pytest.raises(ValueError, match=issue + ".*01/A"):
        evaluate({"01": target}, {("01", "A"): row}, "A")


def test_matching_metadata_and_legacy_timeout_both_count(tmp_path, monkeypatch):
    dataset = load_config("configs/default.yaml")["data"]["hub"]["repo_id"]
    monkeypatch.chdir(tmp_path)
    gold = {k: dict(label(), split="dev") for k in ("1", "2")}
    records = {
        ("1", "A"): dict(prediction=6.2, dataset=dataset, split="dev"),
        ("2", "A"): dict(prediction=None, stop_reason="timeout"),
    }
    stats = evaluate(gold, records, "A")["metrics"]["A"]["overall"]
    assert stats["n"] == 2 and stats["missing_n"] == 1 and stats["micro_acc5"] == 0.5
    gold["2"]["split"] = "test"
    with pytest.raises(ValueError, match="mixed answer split"):
        evaluate(gold, records, "A")


def test_explicit_answer_dataset_takes_precedence():
    gold = {"1": dict(label(), dataset="team/reviewed")}
    row = dict(prediction=6.2, dataset="team/reviewed")
    assert evaluate(gold, {("1", "A"): row}, "A")["metrics"]["A"]["overall"]["correct_n"] == 1
    row["dataset"] = "team/draft"
    with pytest.raises(ValueError, match="dataset"):
        evaluate(gold, {("1", "A"): row}, "A")


@pytest.mark.parametrize("override", [None, "draft"])
def test_private_notebook_selects_reviewed_build_by_default(tmp_path, monkeypatch, override):
    monkeypatch.setenv("CHARTBENCH_ROOT", str(tmp_path))
    monkeypatch.delenv("CHARTBENCH_BUILD", raising=False)
    if override:
        monkeypatch.setenv("CHARTBENCH_BUILD", override)
    build = tmp_path / (override or "v7-r3-reviewed")
    private = build / "private"
    private.mkdir(parents=True)
    inventory = dict(source_revision="r", seed=42, sample_2754="illustration",
                     state="draft" if override else "frozen")
    (private / "inventory.json").write_text(json.dumps(inventory), encoding="utf8")
    checked = []
    monkeypatch.setattr("chartlens.tv1.freeze.verify", checked.append)
    notebook = Path(__file__).parents[1] / "notebooks/tv1_evaluation.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    env = {}
    for cell in cells:
        if cell["id"] in ("tv1-2", "tv1-8"):
            exec("".join(cell["source"]), env)
    assert env["out"] == build
    assert checked == ([] if override else [build])
    assert env["predictions"][0] == tmp_path / "runs" / build.name / "A_dev" / "predictions.jsonl"


def test_legacy_direct_and_other_pipelines_keep_failed_predictions():
    gold = {k: label() for k in ("1", "2", "3", "4")}
    records = {}
    for qid, text in [("1", "Đáp án là 6,2%"), ("2", "6,2 phần trăm"),
                      ("3", "3 hoặc 6,2%"), ("4", "6,2%")]:
        records[qid, "A"] = dict(raw_output=text, prediction=parse_number(text),
                                 num_model_calls=1, num_tool_calls=0, trace={})
        records[qid, "D"] = dict(raw_output='{"category":"2020"}', prediction="6,2 phần trăm")
    records["4", "A"].update(prediction=None, stop_reason="no_number")
    records["3", "D"]["status"] = "failed"
    result = evaluate(gold, records, "AD")
    assert result["normalized_direct_ids"] == ["1", "2", "3"]
    assert result["metrics"]["A"]["overall"]["correct_n"] == 2
    assert result["metrics"]["D"]["overall"]["correct_n"] == 3
    assert records["1", "A"]["prediction"] == 62


def test_bad_trace_keeps_accuracy_and_excludes_unverified_call_counts():
    gold = {q: label() for q in ("bad", "good")}
    records = {
        ("bad", "B"): dict(prediction=6.2, trace=[], model_calls=89, tool_calls=71),
        ("good", "B"): dict(prediction=None, stop_reason="timeout", model_calls=2, tool_calls=1,
                            trace={"events": [
                                {"type": "model"}, {"type": "tool", "executed": False},
                                {"type": "model"}, {"type": "tool", "executed": True, "error": "timeout"},
                            ]}),
    }
    report = evaluate(gold, records, "B")
    assert [x["id"] for x in report["trace_issues"]] == ["bad"]
    stats = report["metrics"]["B"]["overall"]
    assert stats["verified_n"] == stats["tool_use_n"] == stats["mean_tool_calls"] == 1
    assert stats["mean_model_calls"] == 2
    assert stats["micro_acc5"] == stats["missing_rate"] == 0.5
    with pytest.raises(ValueError, match="bad/B"):
        evaluate(gold, records, "B", strict_trace=True)


def test_events_and_turns():
    row = dict(trace={"turns": [
        {"raw_output": "invalid JSON"},
        {"raw_output": "blocked", "tool": {"name": "ocr", "executed": False}},
        {"raw_output": "zoom", "tool": "zoom", "executed": True},
        {"raw_output": "final"},
    ]}, model_calls=4, tool_calls=1)
    assert audit_calls(row, "C") == (4, 1, None)
    row["trace"]["turns"][2]["tool"] = "read_text"
    assert "disallowed" in audit_calls(row, "C")[2]
    assert audit_calls(row, "B") == (4, 1, None)
    assert "Conflicting" in audit_calls(dict(row, num_tool_calls=0), "B")[2]
    assert "observed" in audit_calls(dict(row, model_calls=9), "B")[2]
    assert "invalid" in audit_calls(dict(row, tool_calls=True), "B")[2]
    assert "invalid" in audit_calls(dict(row, tool_calls=-1), "B")[2]
    assert "explicit" in audit_calls(dict(row, trace=[{"type": "tool"}]), "B")[2]
    assert "No model" in audit_calls(dict(row, trace=[{"type": "tool", "executed": True}]), "B")[2]
    assert "separate" in audit_calls(dict(row, trace=[{"type": "model", "executed": True}]), "B")[2]


def test_existing_fixed_trace_including_failed_call():
    trace = dict(keywords={"series": None}, ocr=[], color=None, bar={})
    row = dict(trace=trace, raw_output="{}", num_model_calls=1, num_tool_calls=3, stop_reason="answered")
    assert audit_calls(row, "D") == (1, 3, None)
    trace["keywords"]["series"] = "Blue"
    trace["color"] = [0, 0, 255]
    row["num_tool_calls"] = 4
    assert audit_calls(row, "D") == (1, 4, None)
    del trace["bar"]
    row.update(stop_reason="not_found:find_bar", num_tool_calls=2)
    assert "observed (1, 3)" in audit_calls(row, "D")[2]
    row.update(num_tool_calls=3)
    assert audit_calls(row, "D") == (1, 3, None)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_cli_tables_and_intervals(tmp_path, monkeypatch):
    answers, predictions, out = [tmp_path / name for name in ("answers.jsonl", "predictions.jsonl", "ab.json")]
    answers.write_text(json.dumps(dict(label(), id="q")) + "\n", encoding="utf8")
    rows = [dict(qid="q", config="A", raw_output="6,2%", prediction=62, trace={},
                 latency_s=1.25, num_model_calls=1, num_tool_calls=0),
            dict(id="q", config="B", prediction=None, stop_reason="timeout", trace=[{"type": "model"}],
                 model_calls=1, tool_calls=0)]
    predictions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    original = predictions.read_bytes()
    args = ["tv1", "--answers", str(answers), "--predictions", str(predictions), "--configs", "AB",
            "--strict-trace", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert predictions.read_bytes() == original
    report = json.loads(out.read_text(encoding="utf8"))
    assert report["scoring"] == {"decimal_mark": ".", "strict_trace": True}
    metrics = read_csv(out.with_suffix(".metrics.csv"))
    assert len(metrics) == 4 and metrics[0]["mean_latency_ms"] == "1250.0"
    assert metrics[2]["missing_n"] == metrics[2]["n"] == "1"
    assert metrics[2]["mre"] == "" and metrics[2]["mre_n"] == "0"
    assert read_csv(out.with_suffix(".trace.csv")) == []
    comparisons = read_csv(out.with_suffix(".comparisons.csv"))
    assert len(comparisons) == 2
    for row in comparisons:
        assert row["pair"] == "B-A"
        pair = report["comparisons"]["B-A"][row["metric"]]
        assert float(row["delta_pp"]) == pair["delta_pp"] == -100
        assert [float(row[k]) for k in ("lower_pp", "upper_pp")] == pair["ci95_pp"]
    tex = out.with_suffix(".tex").read_text(encoding="utf8")
    assert tex.count(r"\begin{table*}") == 3
    assert r"vertical\_single" in tex and r"Acc@5\%" in tex
    assert "100.00 (1/1)" in tex and "N/A" in tex


def test_unverified_trace_export(tmp_path):
    data = evaluate({"q": label()}, {("q", "C"): dict(prediction="6,2%", trace=[])}, "C")
    out = tmp_path / "one.json"
    write_report(data, out)
    assert read_csv(out.with_suffix(".trace.csv")) == data["trace_issues"]
    stats = read_csv(out.with_suffix(".metrics.csv"))[0]
    assert stats["tool_use_rate"] == stats["mean_tool_calls"] == ""
    assert stats["verified_n"] == "0" and stats["correct_n"] == "1"
    assert read_csv(out.with_suffix(".comparisons.csv")) == []
