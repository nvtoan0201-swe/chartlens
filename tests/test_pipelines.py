from types import SimpleNamespace

import pytest
from PIL import Image

from chartlens.io import read_jsonl
from chartlens.pipelines import DirectAnswer, FixedPipeline
from chartlens.runner import run_pipeline
from chartlens.toolkit import ToolNotFound, load_toolkit
from conftest import FakeModel

KEYWORDS = '{"series": "Malaysia", "category": "2016"}'


def fake_tools(**overrides):
    t = dict(
        read_text=lambda img: [{"text": "Malaysia", "box": (0, 0, 10, 5)}],
        get_color=lambda img, ocr, series: (255, 0, 0),
        locate_bar=lambda img, ocr, cat, color: SimpleNamespace(box=(1, 2, 3, 4), annotated=Image.new("RGB", (4, 4))),
        read_value_label=lambda *args: {"status": "missing"},
        measure_value=lambda img, ocr, bar: 35.2,
    )
    t.update(overrides)
    return SimpleNamespace(**t)


def test_direct_answer(samples):
    assert DirectAnswer(FakeModel("35.2"))(samples[0]) == {
        "prediction": 35.2, "raw_output": "35.2", "num_model_calls": 1, "stop_reason": "answered"}
    assert DirectAnswer(FakeModel("I don't know"))(samples[0])["stop_reason"] == "no_number"


def test_fixed_pipeline_success_saves_artifact(samples, tmp_path):
    out = FixedPipeline(FakeModel(KEYWORDS), fake_tools(), tmp_path / "art")(samples[0])
    assert out["prediction"] == 35.2
    assert out["stop_reason"] == "answered"
    assert (out["num_model_calls"], out["num_tool_calls"]) == (1, 5)
    assert out["trace"]["value_source"] == "measure_value"
    assert out["trace"]["color"] == [255, 0, 0]
    assert out["trace"]["ocr"] == [{"text": "Malaysia", "box": [0, 0, 10, 5]}]
    assert (tmp_path / "art" / "q0_bar.png").exists()


def test_fixed_pipeline_single_series_skips_legend(samples):
    out = FixedPipeline(FakeModel('{"series": null, "category": "B"}'), fake_tools(), None)(samples[0])
    assert out["num_tool_calls"] == 4 and out["trace"]["color"] is None


def _not_found(*args):
    raise ToolNotFound("no bar of color (255, 0, 0) near '2016'")


def _not_implemented(*args):
    raise NotImplementedError


@pytest.mark.parametrize("model_reply, toolkit, stop_reason", [
    ("sorry", fake_tools(), "keyword_parse_failed"),
    (KEYWORDS, fake_tools(locate_bar=_not_found), "not_found:locate_bar"),
    (KEYWORDS, fake_tools(measure_value=lambda *a: 1 / 0), "tool_error:measure_value"),
    (KEYWORDS, fake_tools(read_text=_not_implemented), "not_implemented:read_text"),
])
def test_fixed_pipeline_failures(samples, model_reply, toolkit, stop_reason):
    out = FixedPipeline(FakeModel(model_reply), toolkit)(samples[0])
    assert out["stop_reason"] == stop_reason
    assert "prediction" not in out


def test_runner_resume_and_errors(samples, tmp_path):
    run_dir = tmp_path / "run"
    run_pipeline(DirectAnswer(FakeModel("7")), "A", samples, run_dir, limit=2)
    assert len(list(read_jsonl(run_dir / "predictions.jsonl"))) == 2
    with (run_dir / "predictions.jsonl").open("ab") as f:
        f.write(b'{"id":"q2","raw_output":"\xe1')

    def broken(sample):
        raise RuntimeError("boom")

    summary = run_pipeline(broken, "A", samples, run_dir)  # resumes: only q2 runs
    records = list(read_jsonl(run_dir / "predictions.jsonl", strict=True))
    assert (run_dir / "predictions.partial").read_bytes().startswith(b'{"id":"q2"')
    assert [r["qid"] for r in records] == ["q0", "q1", "q2"]
    assert records[0]["prediction"] == 7.0 and records[0]["latency_s"] >= 0
    assert records[0]["id"] == "q0" and records[0]["dataset"] == "ChartBench-VI"
    assert records[0]["status"] == "ok" and records[2]["status"] == "failed"
    assert records[0]["latency_ms"] == round(records[0]["latency_s"] * 1000)
    assert (records[0]["model_calls"], records[0]["tool_calls"]) == (1, 0)
    assert records[2]["stop_reason"] == "error" and "boom" in records[2]["error"]
    assert summary["n"] == 3 and summary["stop_reasons"] == {"answered": 2, "error": 1}
    with pytest.raises(ValueError, match="different configuration"):
        run_pipeline(broken, "D", samples, run_dir)


def test_fixed_label_precedes_measurement_and_legacy_tools_work(samples):
    tools = fake_tools(read_value_label=lambda *args: {"status": "success", "value": 0},
                       measure_value=_not_implemented)
    tools.legend_color, tools.find_bar = tools.get_color, tools.locate_bar
    del tools.get_color, tools.locate_bar
    out = FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])
    assert out["prediction"] == 0 and out["num_tool_calls"] == 4
    assert out["trace"]["value_source"] == "read_value_label"


def test_fixed_ambiguous_or_failed_label(samples):
    tools = fake_tools(read_value_label=lambda *a: {"status": "ambiguous"})
    out = FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])
    assert out["prediction"] == 35.2 and out["trace"]["label_status"] == "ambiguous"
    tools.read_value_label = lambda *a: {"status": "error", "error": "OCR failed"}
    out = FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])
    assert out["stop_reason"] == "tool_error:read_value_label"
    assert out["num_tool_calls"] == 4 and out["trace"]["steps"][-1]["executed"]
    tools.read_text = _not_found
    assert FixedPipeline(FakeModel(KEYWORDS), tools)(samples[0])["num_tool_calls"] == 1


def test_load_toolkit_checks_module_and_functions():
    with pytest.raises(SystemExit, match="needs the toolkit"):
        load_toolkit("chartlens.no_such_tools")
    with pytest.raises(SystemExit, match="missing: read_text"):
        load_toolkit("chartlens.prompts")
