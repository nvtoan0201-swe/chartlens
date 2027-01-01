import json
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from chartlens.config import load_config
from chartlens.model.remote import OutOfMemoryError
from chartlens.pipelines import build_pipeline
from chartlens.views import View


CROP = '{"action":"crop","image_id":0,"box":[4,2,14,10]}'
ZOOM = '{"action":"zoom","image_id":1,"factor":2}'
ANSWER = '{"action":"answer","value":6.2}'


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def chat(self, messages):
        self.requests.append(deepcopy(messages))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_agent(model, tmp_path, **limits):
    cfg = load_config("configs/default.yaml")
    cfg["agent"].update(limits)
    cfg["toolkit"] = "not_installed"
    return build_pipeline("C", model, cfg, tmp_path)


def images(messages):
    return [item["image"] for msg in messages if msg["role"] == "user"
            for item in msg["content"] if item["type"] == "image"]


def test_answer_without_tools(samples, tmp_path):
    model = ScriptedModel('{"action":"answer","value":0}')
    out = make_agent(model, tmp_path)(samples[0])
    assert out["stop_reason"] == "answered" and out["prediction"] == 0.0
    assert (out["num_model_calls"], out["num_tool_calls"]) == (1, 0)
    assert samples[0].question in model.requests[0][0]["content"][1]["text"]
    assert not (tmp_path / "artifacts").exists()


def test_tv1_turns_distinguish_requested_and_executed_tools(samples, tmp_path):
    model = ScriptedModel(CROP, "bad JSON", '{"action":"read_text","image_id":0}',
                          '{"action":"zoom","image_id":7,"factor":2}', ZOOM, ANSWER)
    out = make_agent(model, tmp_path, max_turns=6)(samples[0])
    turns = out["trace"]["turns"]
    assert len(turns) == out["num_model_calls"] == 6
    assert all(t["type"] == "turn" for t in turns)
    assert [t.get("tool") for t in turns] == [
        {"name": "crop", "executed": True},
        None,
        {"name": "read_text", "executed": False},
        {"name": "zoom", "executed": False},
        {"name": "zoom", "executed": True},
        None,
    ]
    assert all(t["executed"] == t.get("tool", {}).get("executed", False) for t in turns)
    assert sum(t["tool"]["executed"] for t in turns if "tool" in t) == out["num_tool_calls"] == 2


def test_nested_views_reattempt_and_last_answer(samples, tmp_path):
    model = ScriptedModel(CROP, "bad JSON", ZOOM, '{"action":"crop","image_id":2,"box":[3,5,13,9]}',
                          '{"action":"zoom","image_id":1,"factor":3}', ANSWER)
    sample = samples[0]
    sample.qid = "../unsafe:id"
    out = make_agent(model, tmp_path, max_turns=6)(sample)
    assert out["prediction"] == 6.2 and out["raw_output"] == ANSWER
    assert (out["num_model_calls"], out["num_tool_calls"]) == (6, 4)
    turns = out["trace"]["turns"]
    assert [t["status"] for t in turns] == [
        "tool_ok", "invalid_json", "tool_ok", "tool_ok", "tool_ok", "answered"]
    assert turns[3]["result"] == {"image_id": 3, "size": [10, 4], "origin": [5.5, 4.5], "scale": 2}
    assert turns[4]["result"] == {"image_id": 4, "size": [30, 24], "origin": [4, 2], "scale": 3}
    assert "Invalid JSON" in model.requests[2][-1]["content"][-1]["text"]
    assert "Last turn" in model.requests[-1][-1]["content"][-1]["text"]
    assert [[im.size for im in images(req)] for req in model.requests] == [
        [(32, 32)], [(32, 32), (10, 8)], [(32, 32), (10, 8)],
        [(32, 32), (20, 16)], [(32, 32), (10, 4)], [(32, 32), (30, 24)]]
    for t in turns:
        if t["executed"]:
            path = Path(t["artifact"])
            assert path.parent == tmp_path / "artifacts"
            with Image.open(path) as im:
                assert list(im.size) == t["result"]["size"]
    json.dumps(out, allow_nan=False)


def test_mapping_to_original():
    original = View(Image.new("RGB", (200, 150)))
    crop = original.apply({"action": "crop", "box": [100, 50, 200, 150]})
    zoom = crop.apply({"action": "zoom", "factor": 2})
    assert zoom.to_original(40, 20) == (120, 60)
    nested = zoom.apply({"action": "crop", "box": [30, 10, 60, 30]})
    assert nested.to_original(10, 10) == (120, 60)


def test_strict_mode_and_multiple_commands_cannot_bypass_turn_limit(samples, tmp_path):
    strict = make_agent(ScriptedModel(ANSWER + "."), tmp_path, max_turns=1, allow_trailing_period=False)
    multiple = make_agent(ScriptedModel(ANSWER + CROP), tmp_path, max_turns=1)
    for agent in (strict, multiple):
        row = agent(samples[0])
        assert row["prediction"] is None and row["stop_reason"] == "max_turns"
        assert row["num_model_calls"] == 1 and row["num_tool_calls"] == 0


@pytest.mark.parametrize("reply, status", [
    ("6.2", "invalid_action"),
    ("[1, 2]", "invalid_action"),
    ("not json", "invalid_json"),
    ('{"action":"answer","value":1,"value":2}', "invalid_json"),
    ('{"action":"answer","value":1,"value":2}.', "invalid_json"),
    ('{"action":"answer","value":true}.', "invalid_action"),
    ('{"action":"read_text","image_id":0}.', "forbidden"),
    ('{"action":"crop","image_id":0,"box":[0,0,33,10]}.', "invalid_action"),
    ('{"action":"answer","value":NaN}', "invalid_json"),
    ('{"action":"answer","value":1e999}', "invalid_action"),
    ('{"action":"answer","value":true}', "invalid_action"),
    ('{"action":"answer","value":"6,2%"}', "invalid_action"),
    ('{"action":"answer","value":6,"tool":"read_text"}', "invalid_action"),
    ('{"action":"read_text","image_id":0}', "forbidden"),
    ('{"action":"measure_value"}', "forbidden"),
    ('{"action":"zoom","image_id":false,"factor":2}', "invalid_action"),
    ('{"action":"zoom","image_id":-1,"factor":2}', "invalid_action"),
    ('{"action":"zoom","image_id":0,"factor":5}', "invalid_action"),
    ('{"action":"zoom","image_id":0,"factor":2.5}', "invalid_action"),
    ('{"action":"crop","image_id":0,"box":[0,0,33,10]}', "invalid_action"),
    ('{"action":"crop","image_id":0,"box":[0,1,1,1]}', "invalid_action"),
    ('{"action":"crop","image_id":0,"box":[0,0,true,4]}', "invalid_action"),
    ('{"action":"crop","image_id":0}', "invalid_action"),
])
def test_rejected_commands_never_run(reply, status, samples, tmp_path):
    model = ScriptedModel(reply, ANSWER)
    out = make_agent(model, tmp_path, max_turns=2)(samples[0])
    turn = out["trace"]["turns"][0]
    assert turn["status"] == status and not turn["executed"]
    assert turn["raw_output"] == reply
    assert (out["num_model_calls"], out["num_tool_calls"]) == (2, 0)
    assert out["prediction"] == 6.2


def test_no_fallback_and_fresh_state(samples, tmp_path):
    model = ScriptedModel(CROP, "oops", ZOOM, '{"action":"answer","value":-2}')
    agent = make_agent(model, tmp_path, max_turns=2)
    out = agent(samples[0])
    assert out["prediction"] is None and out["stop_reason"] == "max_turns"
    assert out["num_model_calls"] == 2 and out["num_tool_calls"] == 1
    second = agent(samples[1])
    assert len(model.requests[2]) == 1
    assert second["trace"]["turns"][0]["status"] == "invalid_action"
    assert second["prediction"] == -2 and second["num_tool_calls"] == 0


def test_pixel_limit_and_failed_execution(samples, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("test failure")

    monkeypatch.setattr(View, "apply", fail)
    out = make_agent(ScriptedModel(CROP, CROP), tmp_path, max_pixels=79, max_turns=1)(samples[0])
    assert out["num_tool_calls"] == 0 and out["stop_reason"] == "max_turns"
    assert "too large" in out["trace"]["turns"][0]["observation"]
    out = make_agent(ScriptedModel(CROP, ANSWER), tmp_path)(samples[0])
    assert out["num_tool_calls"] == 1 and out["prediction"] == 6.2
    assert out["trace"]["turns"][0]["status"] == "tool_error"
    assert out["trace"]["turns"][0]["tool"] == {"name": "crop", "executed": True}


@pytest.mark.parametrize("error, reason", [
    (TimeoutError(), "timeout"), (OutOfMemoryError(), "oom"), (RuntimeError(), "model_error"),
    (None, "model_error"), ({"action": "answer"}, "model_error"), ("\ud800", "model_error"),
])
def test_failed_chat_preserves_trace(samples, tmp_path, error, reason):
    out = make_agent(ScriptedModel(CROP, error), tmp_path)(samples[0])
    assert out["stop_reason"] == reason and out["prediction"] is None
    assert (out["num_model_calls"], out["num_tool_calls"]) == (2, 1)
    failed = out["trace"]["turns"][-1]
    assert failed["status"] == reason and failed["type"] == "turn"
    assert "tool" not in failed and not failed["executed"]


def test_late_answer_is_not_accepted(monkeypatch, samples, tmp_path):
    from types import SimpleNamespace

    clock = iter([0, 1, 11])
    monkeypatch.setattr("chartlens.pipelines.agent.time", SimpleNamespace(monotonic=lambda: next(clock)))
    out = make_agent(ScriptedModel(ANSWER), tmp_path, timeout_s=10)(samples[0])
    assert out["stop_reason"] == "timeout" and out["prediction"] is None
    assert out["num_model_calls"] == 1
