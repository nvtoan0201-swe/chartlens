import dataclasses
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from chartlens.io import read_jsonl
from chartlens.pipelines import DirectAnswer, FixedPipeline
from chartlens.pipelines.fixed import _label_in_question
from chartlens.runner import run_pipeline
from chartlens.toolkit import ToolNotFound, load_toolkit
from conftest import FakeModel

KEYWORDS = '{"series": "Malaysia", "category": "2016"}'


def fake_tools(**overrides):
    t = dict(
        read_text=lambda img: [{"text": "Malaysia", "box": (0, 0, 10, 5)}],
        get_color=lambda img, ocr, series: (255, 0, 0),
        locate_bar=lambda img, ocr, cat, color: SimpleNamespace(box=(1, 2, 3, 4), annotated=Image.new("RGB", (4, 4))),
        read_value_label=lambda img, ocr, bar: {"status": "success", "value": 6.2},
        measure_value=lambda img, ocr, bar: 35.2,
    )
    t.update(overrides)
    return SimpleNamespace(**t)


def tool_names(out):
    return [e["name"] for e in out["trace"]["events"] if e["type"] == "tool"]


def test_direct_answer(samples):
    assert DirectAnswer(FakeModel("6,2"))(samples[0]) == {
        "prediction": 6.2, "raw_output": "6,2", "num_model_calls": 1, "num_tool_calls": 0,
        "stop_reason": "answered",
        "trace": {"events": [{"type": "model", "status": "ok", "raw_output": "6,2"}]}}
    assert DirectAnswer(FakeModel("I don't know"))(samples[0])["stop_reason"] == "no_number"


def test_fixed_pipeline_reads_label_first_and_saves_artifact(samples, tmp_path):
    out = FixedPipeline(FakeModel(KEYWORDS), fake_tools(), tmp_path / "art")(samples[0])
    assert (out["prediction"], out["stop_reason"]) == (6.2, "answered")
    assert (out["num_model_calls"], out["num_tool_calls"]) == (1, 4)
    assert tool_names(out) == ["read_text", "get_color", "locate_bar", "read_value_label"]
    assert out["trace"]["events"][3]["params"] == {"category": "2016", "color": [255, 0, 0]}
    assert out["trace"]["value_source"] == "label" and "measure_reason" not in out["trace"]
    assert out["trace"]["color"] == [255, 0, 0]
    assert out["trace"]["ocr"] == [{"text": "Malaysia", "box": [0, 0, 10, 5]}]
    assert (tmp_path / "art" / "q0_bar.png").exists()


def test_fixed_pipeline_accepts_printed_zero(samples):
    tools = fake_tools(read_value_label=lambda *a: {"status": "success", "value": 0})
    out = FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])
    assert out["prediction"] == 0 and out["trace"]["value_source"] == "label"


@pytest.mark.parametrize("status", ["missing", "ambiguous"])
def test_fixed_pipeline_measures_without_a_clear_label(samples, status):
    tools = fake_tools(read_value_label=lambda *a: {"status": status})
    out = FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])
    assert out["prediction"] == 35.2 and out["num_tool_calls"] == 5
    assert out["trace"]["value_source"] == "axis"
    assert out["trace"]["measure_reason"] == f"label_{status}"


def test_fixed_pipeline_single_series_skips_legend(samples):
    out = FixedPipeline(FakeModel('{"series": null, "category": "B"}'), fake_tools(), None)(samples[0])
    assert out["num_tool_calls"] == 3 and out["trace"]["color"] is None


def test_fixed_pipeline_passes_vision_settings(samples):
    seen = {}
    tools = fake_tools(read_text=lambda img, **kwargs: seen.update(kwargs) or [])
    FixedPipeline(FakeModel(KEYWORDS), tools, settings={"ocr_scale": 3})(samples[0])
    assert seen == {"settings": {"ocr_scale": 3}}


def _not_found(*args):
    raise ToolNotFound("no bar of color (255, 0, 0) near '2016'")


def _not_implemented(*args):
    raise NotImplementedError


MISSING = {"read_value_label": lambda *a: {"status": "missing"}}


@pytest.mark.parametrize("model_reply, toolkit, stop_reason, tool_calls", [
    ("sorry", fake_tools(), "keyword_json_invalid", 0),
    ('{"series": null}', fake_tools(), "keyword_schema_invalid", 0),
    (KEYWORDS, fake_tools(read_text=_not_implemented), "not_implemented:read_text", 1),
    (KEYWORDS, fake_tools(locate_bar=_not_found), "not_found:locate_bar", 3),
    (KEYWORDS, fake_tools(read_value_label=lambda *a: None), "tool_error:read_value_label", 4),
    (KEYWORDS, fake_tools(read_value_label=lambda *a: {"status": "success", "value": float("nan")}),
     "tool_error:read_value_label", 4),
    (KEYWORDS, fake_tools(**MISSING, measure_value=lambda *a: 1 / 0), "tool_error:measure_value", 5),
    (KEYWORDS, fake_tools(**MISSING, measure_value=_not_found), "not_found:measure_value", 5),
])
def test_fixed_pipeline_failures(samples, model_reply, toolkit, stop_reason, tool_calls):
    out = FixedPipeline(FakeModel(model_reply), toolkit)(samples[0])
    assert out["stop_reason"] == stop_reason and out["error"]
    assert out["num_tool_calls"] == tool_calls  # the call that failed is counted
    assert "prediction" not in out


class FailingModel:
    total_model_time_s = 0.0

    def __init__(self, error):
        self.error = error

    def ask(self, image, prompt):
        raise self.error


@pytest.mark.parametrize("error, reason", [
    (TimeoutError("slow"), "timeout"),
    (RuntimeError("server returned 500"), "model_error"),
    (type("OutOfMemoryError", (RuntimeError,), {})("CUDA"), "oom"),
])
def test_records_have_v7_fields_and_pass_the_tv1_call_audit(samples, tmp_path, error, reason):
    from chartlens.tv1.trace import audit_calls

    runs = [
        ("A", DirectAnswer(FakeModel("6,2")), "answered", (1, 0)),
        ("A", DirectAnswer(FailingModel(error)), reason, (1, 0)),
        ("D", FixedPipeline(FakeModel(KEYWORDS), fake_tools()), "answered", (1, 4)),
        ("D", FixedPipeline(FakeModel(KEYWORDS), fake_tools(locate_bar=_not_found)), "not_found:locate_bar", (1, 3)),
        ("D", FixedPipeline(FakeModel("sorry"), fake_tools()), "keyword_json_invalid", (1, 0)),
        ("D", FixedPipeline(FailingModel(error), fake_tools()), reason, (1, 0)),
    ]
    for i, (config, pipeline, stop_reason, calls) in enumerate(runs):
        run_pipeline(pipeline, config, samples[:1], tmp_path / str(i), dataset="demo")
        row = next(read_jsonl(tmp_path / str(i) / "predictions.jsonl"))
        assert (row["dataset"], row["id"], row["qid"]) == ("demo", "q0", "q0")
        assert row["stop_reason"] == stop_reason
        assert row["status"] == ("ok" if stop_reason == "answered" else "failed")
        assert row["latency_ms"] == round(row["latency_s"] * 1000)
        assert (row["model_calls"], row["tool_calls"]) == calls
        assert audit_calls(row, config) == (*calls, None)


def test_runner_resume_and_errors(samples, tmp_path):
    run_dir = tmp_path / "run"
    run_pipeline(DirectAnswer(FakeModel("7")), "A", samples, run_dir, limit=2)
    assert len(list(read_jsonl(run_dir / "predictions.jsonl"))) == 2

    def broken(sample):
        raise RuntimeError("boom")

    summary = run_pipeline(broken, "A", samples, run_dir)  # resumes: only q2 runs
    records = list(read_jsonl(run_dir / "predictions.jsonl"))
    assert [r["qid"] for r in records] == ["q0", "q1", "q2"]
    assert records[0]["prediction"] == 7.0 and records[0]["latency_s"] >= 0
    assert records[2]["stop_reason"] == "error" and "boom" in records[2]["error"]
    assert summary["n"] == 3 and summary["stop_reasons"] == {"answered": 2, "error": 1}


def test_load_toolkit_checks_module_and_functions():
    with pytest.raises(SystemExit, match="needs the toolkit"):
        load_toolkit("chartlens.no_such_tools")
    with pytest.raises(SystemExit, match="missing: read_text"):
        load_toolkit("chartlens.prompts")


def _chart_tools(colors, legend=()):
    """Real TV3 geometry on a drawn chart. Only the OCR text is supplied."""
    from PIL import ImageDraw

    from chartlens import tools
    from chartlens.config import load_config
    from chartlens.tools.layout import segment
    from chartlens.tools.ocr import Observations

    settings = load_config("configs/default.yaml")["vision"]
    image = Image.new("RGB", (480, 380), "white")
    draw = ImageDraw.Draw(image)
    draw.line((60, 50, 60, 300, 440, 300), fill="black")
    for x, top, color in zip((100, 133, 300, 333) if len(set(colors)) > 1 else (100, 300), (150, 100, 180, 120), colors):
        draw.rectangle((x, top, x + 29, 299), fill=color)
    ocr = Observations(segment(image, settings)[0], settings)
    row = lambda role, text, box, **extra: dict(role=role, text=text, box=box, confidence=95, **extra)
    ocr.extend([row("category", "2020", (100, 311, 130, 330)), row("category", "2021", (300, 311, 330, 330)),
                row("candidate", "6,2", (104, 130, 126, 144)), *legend])
    return image, SimpleNamespace(**{**vars(tools), "read_text": lambda img: ocr})


BLUE, RED = (30, 100, 200), (210, 40, 40)


@pytest.mark.parametrize("series", ['"Doanh thu"', "null"])
def test_single_series_without_legend_ignores_the_series_name(samples, series):
    image, tools = _chart_tools([BLUE, BLUE])
    image.save(samples[0].image)
    out = FixedPipeline(FakeModel('{"series": %s, "category": "2020"}' % series), tools)(samples[0])
    assert out["prediction"] == 6.2 and out["trace"]["bar_colors"] == 1
    assert tool_names(out) == ["read_text", "locate_bar", "read_value_label"]


def test_multi_series_still_needs_the_legend(samples):
    image, tools = _chart_tools([BLUE, RED, BLUE, RED])
    image.save(samples[0].image)
    out = FixedPipeline(FakeModel('{"series": "Doanh thu", "category": "2020"}'), tools)(samples[0])
    assert out["trace"]["bar_colors"] == 2 and out["stop_reason"] == "not_found:get_color"


def _legend(*names):
    return [{"role": "legend", "text": name, "box": (0, 0, 9, 9), "confidence": 95, "color": color}
            for name, color in zip(names, (BLUE, RED))]


@pytest.mark.parametrize("colors, legend, series, category, swapped, stop_reason", [
    # One color: the series is an axis label, the category is an axis title or the legend entry.
    ([BLUE, BLUE], (), "2020", "Doanh thu", True, "answered"),
    ([BLUE, BLUE], _legend("Tháng 1"), "2020", "Tháng 1", True, "answered"),
    # Several colors: each keyword is printed in the place of the other one.
    ([BLUE, RED, BLUE, RED], _legend("Điện tử", "Quần áo"), "2020", "Dien tu", True, "answered"),
    # Correct keywords stay, also when the series is an axis label too.
    ([BLUE, RED, BLUE, RED], _legend("Điện tử", "Quần áo"), "Điện tử", "2020", False, "answered"),
    ([BLUE, BLUE], (), "2021", "2020", False, "answered"),
    # Unclear cases fail as before.
    ([BLUE, BLUE], (), "Doanh thu", "Năm", False, "not_found:locate_bar"),
    ([BLUE, RED, BLUE, RED], _legend("Điện tử", "Quần áo"), "2020", "Doanh thu", False, "not_found:get_color"),
])
def test_swapped_keywords(samples, colors, legend, series, category, swapped, stop_reason):
    image, tools = _chart_tools(colors, legend)
    image.save(samples[0].image)
    reply = json.dumps({"series": series, "category": category})
    out = FixedPipeline(FakeModel(reply), tools)(samples[0])
    assert out["trace"]["keywords_swapped"] is swapped and out["stop_reason"] == stop_reason
    assert out["trace"]["keywords"] == {"series": series, "category": category}
    assert out.get("prediction") == (6.2 if stop_reason == "answered" else None)
    if swapped:
        located = next(e for e in out["trace"]["events"] if e.get("name") == "locate_bar")
        assert located["params"]["category"] == "2020"


@pytest.mark.parametrize("question, category, used, stop_reason", [
    # Qwen returned the axis title. The question names one label.
    ("Doanh thu vào năm 2020 là bao nhiêu?", "Năm", "2020", "answered"),
    ("Doanh thu năm 2020, theo biểu đồ?", "Năm", "2020", "answered"),
    # A category on the axis stays, whatever the question names.
    ("Doanh thu vào năm 2021 là bao nhiêu?", "2020", None, "answered"),
    # No label, several labels or only a part of a longer name: fail as before.
    ("Doanh thu là bao nhiêu?", "Năm", None, "not_found:locate_bar"),
    ("Doanh thu năm 2020 và 2021 là bao nhiêu?", "Năm", None, "not_found:locate_bar"),
    ("Doanh thu ngày 2020-01-04 là bao nhiêu?", "Ngày", None, "not_found:locate_bar"),
    ("Doanh thu ngày 04/01/2020 là bao nhiêu?", "Ngày", None, "not_found:locate_bar"),
    ("Doanh thu của mã 12020 là bao nhiêu?", "Mã", None, "not_found:locate_bar"),
])
def test_category_from_question(samples, question, category, used, stop_reason):
    image, tools = _chart_tools([BLUE, BLUE])
    image.save(samples[0].image)
    reply = json.dumps({"series": None, "category": category})
    model = FakeModel(reply)
    out = FixedPipeline(model, tools)(dataclasses.replace(samples[0], question=question))
    assert out["trace"]["category_from_question"] == used and out["stop_reason"] == stop_reason
    assert out["trace"]["keywords"] == {"series": None, "category": category}
    assert out.get("prediction") == (6.2 if stop_reason == "answered" else None)
    assert out["num_model_calls"] == 1


@pytest.mark.parametrize("question, label", [
    ("Số hội viên vào THÁNG  1 là bao nhiêu?", "Tháng 1"),
    ("Số hội viên vào tháng 12 là bao nhiêu?", "Tháng 12"),
    ("Điểm theo thang 1 là bao nhiêu?", None),  # a scale, not a month
    ("Thị phần của LG là bao nhiêu?", "LG"),
    ("Tuổi thọ của Italy là bao nhiêu năm?", None),  # "là" and "Là" are misread labels
])
def test_label_in_question_matches_whole_names_with_marks(question, label):
    ocr = [{"role": "category", "text": text} for text in ("Tháng 1", "Tháng 12", "LG", "là", "Là")]
    assert _label_in_question(question, "Tháng", ocr) == label
