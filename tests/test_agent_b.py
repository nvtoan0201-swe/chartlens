"""Offline B/C exercises. No Hub, Tesseract process, model server or GPU."""

import json
import sys
from unittest.mock import Mock

import pytest

from chartlens import run, tools as tv3
from chartlens.agent_errors import summarize
from chartlens.config import load_config
from chartlens.io import read_jsonl, write_jsonl
from chartlens.model.remote import ServerUnavailable
from chartlens.pipelines import build_pipeline
from chartlens.runner import run_pipeline
from chartlens.schema import Sample
from chartlens.toolkit import ToolNotFound
from chartlens.tools import Bar
from chartlens.tools.ocr import Observations
from chartlens.tv1.evaluate import evaluate
from chartlens.tv1.trace import audit_calls
from conftest import FakeModel
from test_agent import ANSWER, CROP, ZOOM, ScriptedModel, images

OCR = '{"action":"read_text","image_id":0}'
COLOR = '{"action":"get_color","series":"Blue"}'
BAR = '{"action":"locate_bar","category":"2020"}'
LABEL = '{"action":"read_value_label"}'
MEASURE = '{"action":"measure_value"}'


@pytest.fixture
def setup_b(monkeypatch):
    cfg = load_config("configs/default.yaml")
    cfg["vision"]["ocr_scale"] = 3
    cfg["run"]["save_artifacts"] = False
    cfg["toolkit"] = "scripted_vision"
    tools = Mock(spec=["read_text", "get_color", "locate_bar", "read_value_label", "measure_value"])
    monkeypatch.setitem(sys.modules, cfg["toolkit"], tools)
    ocr = Observations(object(), cfg["vision"])
    ocr.append({"role": "category", "text": "Năm 2020", "box": (5, 3, 9, 7), "confidence": 95})
    tools.read_text.return_value = ocr
    tools.get_color.return_value = (12, 30, 200)
    tools.locate_bar.side_effect = lambda image, *_: Bar((5, 3, 9, 7), "vertical", 3, image.copy())
    tools.read_value_label.return_value = {"status": "missing"}
    tools.measure_value.return_value = 6.2
    return cfg, tools


def check_calls(row, models, tools, config="B"):
    json.dumps(row, allow_nan=False)
    assert audit_calls(row, config) == (models, tools, None)


@pytest.mark.parametrize("config", ["B", "C"])
def test_single_period_preserves_raw_reply_and_validates_each_action(setup_b, samples, tmp_path, config):
    cfg, _ = setup_b
    cfg["agent"]["max_turns"] = 2
    answer = '{"action":"answer","value":550.0}.'
    model = ScriptedModel(CROP + ".", answer)
    row = build_pipeline(config, model, cfg, tmp_path)(samples[0])
    assert row["prediction"] == 550.0 and row["raw_output"] == answer
    turns = row["trace"]["turns"]
    assert [t["raw_output"] for t in turns] == [CROP + ".", answer]
    assert all(t["normalization"] == "trailing_period" for t in turns)
    assert json.loads(model.requests[1][1]["content"]) == json.loads(CROP)
    check_calls(row, 2, 1, config)


@pytest.mark.parametrize("config", ["B", "C"])
@pytest.mark.parametrize("bad", [ANSWER + "\n" + CROP, CROP + ANSWER, ANSWER + "." + CROP,
                                 ANSWER + "..", ANSWER + " done.", ANSWER + '{"action":'])
def test_extra_output_requires_a_new_turn(setup_b, samples, tmp_path, config, bad):
    cfg, tools = setup_b
    cfg["agent"]["max_turns"] = 2
    model = ScriptedModel(bad, '{"action":"answer","value":0}')
    row = build_pipeline(config, model, cfg, tmp_path)(samples[0])
    first = row["trace"]["turns"][0]
    assert first["status"] == "invalid_json" and first["raw_output"] == bad
    assert "Extra output" in model.requests[1][-1]["content"][-1]["text"]
    assert "normalization" not in first and not tools.mock_calls
    assert row["prediction"] == 0
    check_calls(row, 2, 0, config)


@pytest.mark.parametrize("config", ["B", "C"])
def test_prompt_shows_one_valid_object_per_example(setup_b, samples, tmp_path, config):
    cfg, _ = setup_b
    model = ScriptedModel(ANSWER)
    build_pipeline(config, model, cfg, tmp_path)(samples[0])
    prompt = model.requests[0][0]["content"][-1]["text"]
    actions = {json.loads(line)["action"] for line in prompt.splitlines() if line.startswith("{")}
    expected = {"crop", "zoom", "answer"}
    if config == "B":
        expected.update({"read_text", "get_color", "locate_bar", "read_value_label", "measure_value"})
    assert actions == expected


def test_ocr_with_period_runs_once_and_preserves_permissions(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    for name, count in (("C", 0), ("B", 1)):
        model = ScriptedModel(OCR + ".\n", ANSWER)
        row = build_pipeline(name, model, cfg, tmp_path)(samples[0])
        assert tools.read_text.call_count == count
        check_calls(row, 2, count, name)


def test_crop_ocr_answer(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    model = ScriptedModel(CROP, '{"action":"read_text","image_id":1}', ANSWER)
    agent = build_pipeline("B", model, cfg, tmp_path)
    row = agent(samples[0])
    third = model.requests[2]
    assert [im.size for im in images(third)] == [(32, 32), (10, 8)]
    assert "Năm 2020" in third[-1]["content"][-1]["text"]
    assert tools.read_text.call_args.args[0].size == (10, 8)
    assert tools.read_text.call_args.kwargs["settings"] is cfg["vision"]
    assert tools.read_text.call_args.kwargs["to_original"](1, 1) == (5, 3)
    assert row["prediction"] == 6.2
    check_calls(row, 3, 2)


def test_unpaired_unicode_escape_does_not_corrupt_jsonl_or_reach_tools(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    malformed = r'{"action":"\ud800"}'
    bad_series = r'{"action":"get_color","series":"\udc00"}.'
    good_series = r'{"action":"get_color","series":"S\u00e1ch"}.'
    model = ScriptedModel(malformed, OCR, bad_series, good_series, ANSWER)
    run_pipeline(build_pipeline("B", model, cfg, tmp_path), "B", samples[:1], tmp_path)
    row, = read_jsonl(tmp_path / "predictions.jsonl")
    turns = row["trace"]["turns"]
    assert turns[0]["raw_output"] == malformed and turns[2]["raw_output"] == bad_series
    assert not turns[0]["executed"] and not turns[2]["executed"]
    assert tools.get_color.call_count == 1 and tools.get_color.call_args.args[2] == "Sách"
    assert row["stop_reason"] == "answered"
    check_calls(row, 5, 2)


@pytest.mark.parametrize("config", ["B", "C"])
def test_answer_immediately(setup_b, samples, tmp_path, config):
    cfg, tools = setup_b
    agent = build_pipeline(config, ScriptedModel(ANSWER), cfg, tmp_path)
    row = agent(samples[0])
    assert row["prediction"] == 6.2 and not tools.mock_calls
    check_calls(row, 1, 0, config)


@pytest.mark.parametrize("command", [
    '{"action":"shell"}', '{"action":"read_text","image_id":true}',
    '{"action":"read_text","image_id":7}', '{"action":"read_text","image_id":0,"ocr":[]}',
    COLOR, BAR, LABEL, MEASURE,
])
def test_rejection_before_dispatch(setup_b, samples, tmp_path, command):
    cfg, tools = setup_b
    row = build_pipeline("B", ScriptedModel(command, ANSWER), cfg, tmp_path)(samples[0])
    assert not tools.mock_calls and row["prediction"] == 6.2
    assert row["trace"]["turns"][0]["tool"]["executed"] is False
    check_calls(row, 2, 0)


def test_exception_counts_once(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    tools.read_text.side_effect = RuntimeError("OCR unavailable")
    model = ScriptedModel(OCR, ANSWER)
    row = build_pipeline("B", model, cfg, tmp_path)(samples[0])
    assert "OCR unavailable" in model.requests[1][-1]["content"][0]["text"]
    assert tools.read_text.call_count == 1 and row["prediction"] == 6.2
    assert row["trace"]["turns"][0]["status"] == "tool_error"
    check_calls(row, 2, 1)


def test_failed_vision_tool_is_in_error_report(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    tools.read_text.side_effect = RuntimeError("OCR unavailable")
    model = ScriptedModel('{"action":"unknown"}', OCR, ANSWER)
    agent = build_pipeline("B", model, cfg, tmp_path)
    run_pipeline(agent, "B", samples[:1], tmp_path)
    report = summarize(tmp_path / "predictions.jsonl")
    assert report["rejected_tool_requests"] == 1 and report["retry_turns"] == 2
    assert report["tool_failures"] == {"count": 1, "total": 1, "rate": 1.0}


@pytest.mark.parametrize("bad", [
    '{"action":"get_color","series":""}', '{"action":"locate_bar","category":true}',
    '{"action":"locate_bar","category":"year","color":[1,2,3]}',
])
def test_only_validated_arguments_reach_tv3(setup_b, samples, tmp_path, bad):
    cfg, tools = setup_b
    model = ScriptedModel(OCR, bad, ANSWER)
    row = build_pipeline("B", model, cfg, tmp_path)(samples[0])
    assert row["trace"]["turns"][1]["status"] == "invalid_action"
    assert len(tools.mock_calls) == 1
    check_calls(row, 3, 1)


@pytest.mark.parametrize("status", ["missing", "ambiguous"])
@pytest.mark.parametrize("crop,cap,counts,stop", [
    (False, 6, (6, 5), "answered"),
    (True, 6, (6, 6), "max_turns"),
    (True, 7, (7, 6), "answered"),
])
def test_grouped_budget(setup_b, samples, tmp_path, status, crop, cap, counts, stop):
    cfg, tools = setup_b
    cfg["agent"]["max_turns"] = cap
    tools.read_value_label.return_value = {"status": status}
    script = [CROP, '{"action":"read_text","image_id":1}'] if crop else [OCR]
    model = ScriptedModel(*script, COLOR, BAR, LABEL, MEASURE, ANSWER)
    row = build_pipeline("B", model, cfg, tmp_path)(samples[0])
    assert row["stop_reason"] == stop
    assert row["prediction"] == (6.2 if stop == "answered" else None)
    check_calls(row, *counts)
    assert len(model.requests) == counts[0] and len(tools.mock_calls) == 5
    image, ocr, category, color = tools.locate_bar.call_args.args
    assert image.size == (32, 32) and ocr is tools.read_text.return_value
    assert category == "2020" and color == (12, 30, 200)
    assert tools.get_color.call_args.args[1] is ocr
    bar = tools.read_value_label.call_args.args[2]
    assert isinstance(bar, Bar) and tools.measure_value.call_args.args[2] is bar
    assert tools.measure_value.call_args.args[1] is ocr
    turn = next(t for t in row["trace"]["turns"] if t.get("value_source"))
    assert turn["value_source"] == "measure_value" and turn["fallback_reason"] == status


def test_label_zero_never_interpolates(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    tools.read_value_label.return_value = {"status": "success", "value": 0}
    answer = '{"action":"answer","value":0}'
    model = ScriptedModel(OCR, BAR, LABEL, MEASURE, answer)
    row = build_pipeline("B", model, cfg, tmp_path)(samples[0])
    assert tools.locate_bar.call_args.args[-1] is None
    assert row["trace"]["turns"][2]["result"] == {"status": "success", "value": 0}
    assert row["trace"]["turns"][3]["status"] == "invalid_action"
    tools.measure_value.assert_not_called()
    assert row["prediction"] == 0
    check_calls(row, 5, 3)


def test_reuse_older_view_without_double_transform(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    model = ScriptedModel(CROP, ZOOM, '{"action":"read_text","image_id":1}', BAR, ANSWER)
    agent = build_pipeline("B", model, cfg, tmp_path)
    row = agent(samples[0])
    assert tools.read_text.call_args.args[0].size == (10, 8)
    assert tools.read_text.call_args.kwargs["to_original"](1, 1) == (5, 3)
    assert row["trace"]["turns"][2]["result"][0]["box"] == [5, 3, 9, 7]
    assert row["trace"]["turns"][3]["result"]["box"] == [5, 3, 9, 7]
    assert [im.size for im in images(model.requests[3])] == [(32, 32), (20, 16)]
    check_calls(row, 5, 4)


def test_b_and_d_share_vision_overrides_per_run(samples, tmp_path, monkeypatch):
    observed = []

    def capture(image, *, settings, to_original=None):
        observed.append(settings["min_chroma"])
        raise ToolNotFound("simulated")

    monkeypatch.setattr(tv3, "read_text", capture)
    cfg = load_config("configs/default.yaml", ["vision.min_chroma=99"])
    b = build_pipeline("B", ScriptedModel(OCR, ANSWER), cfg, tmp_path)
    d = build_pipeline("D", FakeModel('{"series":null,"category":"2020"}'), cfg, tmp_path)
    assert d(samples[0])["stop_reason"] == "not_found:read_text"
    cfg["vision"]["min_chroma"] = 50
    check_calls(b(samples[0]), 2, 1)
    new_b = build_pipeline("B", ScriptedModel(OCR, ANSWER), cfg, tmp_path)
    check_calls(new_b(samples[0]), 2, 1)
    assert observed == [99, 99, 50]


def test_real_tv3_geometry_on_synthetic_chart(tmp_path, monkeypatch):
    from test_vision import BLUE, chart, word

    # Only the text recognition is scripted. TV3 segments real pixels on the cropped view.
    def recognize(gray, regions, settings, numeric):
        if numeric:
            yield word("tick", "0", (28, 294, 40, 306))
            yield word("tick", "80", (28, 94, 40, 106))
        else:
            yield word("category", "2020", (100, 311, 140, 330))
            yield word("legend", "Blue", (220, 7, 318, 22), color=BLUE, swatch=(190, 10, 215, 21))

    monkeypatch.setattr("chartlens.tools.ocr._recognize", recognize)
    chart().save(tmp_path / "demo.png")
    sample = Sample("demo", str(tmp_path / "demo.png"), "Value?")
    cfg = load_config("configs/default.yaml", ["agent.max_turns=7"])
    model = ScriptedModel('{"action":"crop","image_id":0,"box":[10,0,480,380]}',
                          '{"action":"read_text","image_id":1}', COLOR, BAR, LABEL, MEASURE,
                          '{"action":"answer","value":60}')
    row = build_pipeline("B", model, cfg, tmp_path)(sample)
    turns = row["trace"]["turns"]
    assert turns[3]["result"]["box"] == [100, 150, 130, 300]
    assert turns[4]["result"] == {"status": "missing"}
    assert turns[5]["result"] == row["prediction"] == 60
    check_calls(row, 7, 6)


@pytest.mark.parametrize("invalid", [
    {"status": "success", "value": True}, {"status": "success", "value": float("inf")},
    {"status": "missing", "value": 0}, {"status": "unknown"},
])
def test_invalid_label_never_unlocks_measurement(setup_b, samples, tmp_path, invalid):
    cfg, tools = setup_b
    tools.read_value_label.return_value = invalid
    model = ScriptedModel(OCR, BAR, LABEL, MEASURE, ANSWER)
    row = build_pipeline("B", model, cfg, tmp_path)(samples[0])
    assert row["trace"]["turns"][2]["status"] == "tool_error"
    tools.measure_value.assert_not_called()
    check_calls(row, 5, 3)


def test_no_stale_bar_after_failed_reselection_or_new_question(setup_b, samples, tmp_path):
    cfg, tools = setup_b
    tools.get_color.side_effect = ValueError("not found")
    model = ScriptedModel(OCR, BAR, LABEL, COLOR, MEASURE, ANSWER, BAR, ANSWER)
    agent = build_pipeline("B", model, cfg, tmp_path)
    check_calls(agent(samples[0]), 6, 4)
    check_calls(agent(samples[1]), 2, 0)
    tools.measure_value.assert_not_called()
    tools.locate_bar.assert_called_once()


@pytest.mark.parametrize("config", ["B", "C"])
def test_keep_failed_rows_and_distinguish_input_error(setup_b, samples, tmp_path, config):
    cfg, _ = setup_b
    samples[0].image = str(tmp_path / "absent.png")
    model = ScriptedModel(TimeoutError(), CROP, ANSWER)
    agent = build_pipeline(config, model, cfg, tmp_path)
    run_pipeline(agent, config, samples, tmp_path)
    path = tmp_path / "predictions.jsonl"
    before, failed, ok = read_jsonl(path)
    assert before["stop_reason"] == "input_error" and before["num_model_calls"] == 0
    assert before["prediction"] is failed["prediction"] is None
    assert audit_calls(before, config) == (None, None, "Missing or empty trace")
    assert failed["stop_reason"] == "timeout"
    check_calls(failed, 1, 0, config)
    check_calls(ok, 2, 1, config)
    stats = summarize(path)
    assert stats["questions"] == 3 and stats["model_calls"] == 3
    assert stats["stop_reasons"] == {"input_error": 1, "timeout": 1, "answered": 1}
    write_jsonl(tmp_path / "broken.jsonl", [{**failed, "trace": {}}])
    with pytest.raises(ValueError, match="Missing or empty trace"):
        summarize(tmp_path / "broken.jsonl")


@pytest.mark.parametrize("config", ["B", "C"])
def test_server_disconnect_resumes_interrupted_question(setup_b, samples, tmp_path, config):
    cfg, _ = setup_b
    path = tmp_path / "predictions.jsonl"
    model = ScriptedModel(ANSWER, CROP, ServerUnavailable("offline"))
    agent = build_pipeline(config, model, cfg, tmp_path)
    with pytest.raises(SystemExit, match="qid=q1"):
        run_pipeline(agent, config, samples[:2], tmp_path)
    assert [row["qid"] for row in read_jsonl(path)] == ["q0"]
    resumed = build_pipeline(config, ScriptedModel(ANSWER), cfg, tmp_path)
    run_pipeline(resumed, config, samples[:2], tmp_path)
    first, second = read_jsonl(path)
    assert (first["qid"], second["qid"]) == ("q0", "q1")
    check_calls(second, 1, 0, config)


def test_cli_same_budget_separate_runs(setup_b, samples, tmp_path, monkeypatch):
    cfg, _ = setup_b
    model = ScriptedModel(CROP, ANSWER, OCR, ANSWER)
    model.total_model_time_s = 0.0
    load = Mock(return_value=model)
    monkeypatch.setattr(run, "load_model", load)

    def cli(config, name):
        return run.main(["--pipeline", config, "--run-name", name, "--limit", "1", "--set",
                         "agent.max_turns=2", "run.save_artifacts=false", f"toolkit={cfg['toolkit']}",
                         f"data.questions={tmp_path / 'questions.jsonl'}", f"data.image_root={tmp_path / 'img'}",
                         f"run.output_dir={tmp_path}"])

    cli("C", "C_dev")
    c_dir = tmp_path / "C_dev"
    b_dir = tmp_path / "B_dev"
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in c_dir.iterdir()}
    with pytest.raises(SystemExit, match="different pipeline"):
        cli("B", "C_dev")
    assert load.call_count == 1 and len(model.requests) == 2
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in c_dir.iterdir()}
    cli("B", "B_dev")
    assert (b_dir / "config.yaml").read_bytes() == (c_dir / "config.yaml").read_bytes()
    records = {}
    for folder, name in [(c_dir, "C"), (b_dir, "B")]:
        assert load_config(folder / "config.yaml")["agent"]["max_turns"] == 2
        row, = read_jsonl(folder / "predictions.jsonl")
        assert row["id"] == row["qid"] == samples[0].qid and row["config"] == name
        assert row["dataset"] == cfg["data"]["hub"]["repo_id"]
        assert (row["status"], row["model_calls"], row["tool_calls"]) == ("ok", 2, 1)
        records[row["qid"], name] = row
        check_calls(row, 2, 1, name)
    target = {samples[0].qid: dict(table_id="demo", chart_type="bar", answer=6.2, split="dev")}
    report = evaluate(target, records, configs="BC", draws=5, strict_trace=True)
    assert report["trace_issues"] == []
    assert all(report["metrics"][name]["overall"]["verified_n"] == 1 for name in "BC")


def test_cli_refuses_legacy_c_directory_without_marker(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "predictions.jsonl", [{"qid": "001", "config": "C"}])
    monkeypatch.setattr(run, "load_model", lambda cfg: pytest.fail("premature model load"))
    with pytest.raises(SystemExit, match="different pipeline"):
        run.main(["--pipeline", "B", "--run-name", str(tmp_path)])
    assert [p.name for p in tmp_path.iterdir()] == ["predictions.jsonl"]


@pytest.mark.parametrize("issue", ["missing_snapshot", "old_parser", "duplicate", "id_only"])
def test_cli_rejects_incompatible_agent_logs_before_writing(tmp_path, monkeypatch, issue):
    import yaml

    cfg = load_config("configs/default.yaml")
    if issue == "old_parser":
        del cfg["agent"]["allow_trailing_period"]
    if issue != "missing_snapshot":
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    row = {"config": "B", "id": "q0"}
    if issue != "id_only":
        row["qid"] = "q0"
    write_jsonl(tmp_path / "predictions.jsonl", [row, row] if issue == "duplicate" else [row])
    monkeypatch.setattr(run, "load_model", lambda cfg: pytest.fail("premature model load"))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match="new --run-name"):
        run.main(["--pipeline", "B", "--run-name", str(tmp_path)])
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
