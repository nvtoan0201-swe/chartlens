"""TV1 checks use invented values, never the real test labels."""

from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from chartlens.schema import load_samples
from chartlens.tv1.evaluate import correct, evaluate, load_pairs, number
from chartlens.tv1.prepare import write_questions
from chartlens.tv1.source import Chart, locate, normalize, table_id


def test_normalize_and_locate_cell_without_gold():
    train = {"header": ["Brand", "2018", "2019"], "data_points": [
        {"Brand": "X", "2018": 4, "2019": 5}, {"Brand": "Y", "2018": 6, "2019": 7}]}
    test = {"x_data": ["2018", "2019"], "legend": ["X", "Y"], "y_data": [[4.0, 5], [6, 7]]}
    cats, series, values = normalize(train, True)
    assert table_id(cats, series, values) == table_id(*normalize(test, True))
    assert locate("What is the score of Y at Year 2018?", cats, series, "Year", True) == (1, 0)
    assert normalize(train, False)[2] == [[4, 5]]
    with pytest.raises(ValueError, match="Expected one cell"):
        locate("What is the score of Z at Year 2019?", cats, series, "Year", True)


@pytest.mark.parametrize("value,label,flag", [
    ("1.00", "1.0", "exact"), ("4.32", "4.3", "rounded"),
    ("2.15", "2.1", "rounding_review"), ("6", "5", "mismatch"),
])
def test_audit_preserves_source(value, label, flag):
    chart = SimpleNamespace(target=Decimal(value), label=label)
    assert Chart.label_check.fget(chart) == flag
    assert chart.label == label


@pytest.mark.parametrize("text,expected", [
    ("6,2", "6.2"), ("−3,5%", "-3.5"), ("1.234,5", "1234.5"),
    ("1,234.5", "1234.5"), ("0,062", "0.062"), ("1.234", "1.234"),
    ("10 or 20", None), ("NaN", None), ("1e999", None), (True, None), (None, None),
])
def test_numeric_conventions(text, expected):
    assert number(text) == (None if expected is None else Decimal(expected))
    assert number("1.234", ",") == 1234


@pytest.mark.parametrize("gold,pred,expected", [
    (100, 95, True), (100, 105, True), (100, 105.1, False),
    (-100, -104, True), (0, 0, True), (0, 0.001, False), (0, None, False),
])
def test_threshold(gold, pred, expected):
    assert correct(number(pred), number(gold)) == expected


def test_existing_loader_without_answers(tmp_path):
    row = dict(id="001", image="001.png", question="Giá trị là bao nhiêu?")
    adapter = dict(qid=row["id"], image=row["image"], question=row["question"], split="dev")
    write_questions(tmp_path, [row], [adapter])
    assert set(json.loads((tmp_path / "questions.jsonl").read_text(encoding="utf-8"))) == set(row)
    sample, = load_samples(tmp_path / "questions.runner.jsonl", tmp_path, split="dev")
    assert sample.qid == "001" and sample.chart_type is None


def test_direct_normalization_is_auditable_and_never_changes_failed_answers():
    gold = {q: dict(table_id=q, chart_type="vertical_single", answer="6.2") for q in "123"}
    records = {("1", "A"): dict(prediction=62, raw_output="6,2"),
               ("2", "A"): dict(prediction=6.2, raw_output="3 or 6.2"),
               ("3", "A"): dict(prediction=None, raw_output="6.2", stop_reason="timeout")}
    results = evaluate(gold, records, "A")
    assert results["normalized_direct_ids"] == ["1", "2"]
    assert results["metrics"]["A"]["overall"]["micro_acc5"] == pytest.approx(1 / 3)


def test_paired_metrics_and_legacy_runner(tmp_path):
    answers = tmp_path / "answers.jsonl"
    preds = tmp_path / "preds.jsonl"
    def save(path, rows):
        path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    labels = [dict(id=k, table_id=t, chart_type="vertical_single", answer=y)
              for k, t, y in [("01", "T", 100), ("02", "T", 100), ("03", "U", 0)]]
    rows = [dict(qid=l["id"], config="A", prediction=100, latency_s=1.25,
                 num_model_calls=1, num_tool_calls=0) for l in labels]
    rows += [dict(id=l["id"], config="B", prediction=l["answer"], latency_ms=200)
             for l in labels]
    rows[-1]["stop_reason"] = "timeout"
    save(answers, labels)
    save(preds, rows)
    gold, records = load_pairs(answers, [preds], "AB")
    out = evaluate(gold, records, "AB", draws=100)
    a, b = [out["metrics"][k]["overall"] for k in "AB"]
    assert a["micro_acc5"] == pytest.approx(2 / 3) and a["macro_acc5"] == 0.5
    assert a["mean_latency_ms"] == 1250 and b["mean_latency_ms"] == 200
    assert b["mre_n"] == 2 and b["missing_rate"] == pytest.approx(1 / 3)
    assert out["comparisons"]["B-A"]["micro"]["ci95_pp"] == [0, 0]
    rows[-1]["stop_reason"] = "answered"
    save(preds, rows)
    gold, records = load_pairs(answers, [preds], "AB")
    out = evaluate(gold, records, "AB", draws=100)
    assert out["comparisons"]["B-A"]["macro"]["delta_pp"] == 50
    assert out["disagreements_AB"]["only_B_correct"] == ["03"]
    for data, reason in [(rows[:-1], "Missing"), (rows + rows[:1], "Duplicate")]:
        save(preds, data)
        with pytest.raises(ValueError, match=reason):
            load_pairs(answers, [preds], "AB")
    labels[-1]["decision"] = "review"
    save(answers, labels)
    with pytest.raises(ValueError, match="Unresolved"):
        load_pairs(answers, [preds], "AB")
