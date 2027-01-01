import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from chartlens.agent_errors import main, summarize
from chartlens.config import load_config
from chartlens.io import write_jsonl
from chartlens.pipelines import build_pipeline
from chartlens.views import View


def scripted_row(sample, *replies):
    queue = iter(replies)

    def chat(messages):
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        return reply

    cfg = load_config("configs/default.yaml")
    cfg["run"]["save_artifacts"] = False
    cfg["agent"]["max_turns"] = len(replies)
    agent = build_pipeline("C", SimpleNamespace(chat=chat), cfg, ".")
    return {"config": "C", "qid": sample.qid, **agent(sample)}


def test_report_counts_actual_retries_and_executions(samples, tmp_path, capsys):
    crop = '{"action":"crop","image_id":0,"box":[0,0,12,8]}'
    answer = '{"action":"answer","value":0}'
    first = scripted_row(samples[0], crop, "oops", '{"action":"answer","value":1,"value":2}',
                         '{"action":"read_text"}', answer)
    with patch.object(View, "apply", side_effect=OSError("simulated")):
        second = scripted_row(samples[1], crop, TimeoutError())
    last = scripted_row(samples[2], '{"action":"zoom","image_id":0,"factor":0}')
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [first, second, last])
    before = path.read_bytes()
    main([str(path)])
    report = json.loads(capsys.readouterr().out)
    assert path.read_bytes() == before
    assert report["model_calls"] == 8 and report["calls_without_reply"] == 1
    assert report["invalid_json"] == {"count": 1, "total": 7, "rate": 1 / 7}
    assert report["invalid_fields"] == {"count": 2, "total": 7, "rate": 2 / 7}
    assert report["forbidden_actions"]["count"] == 1
    assert report["rejected_tool_requests"] == 2
    assert report["tool_failures"] == {"count": 1, "total": 2, "rate": 0.5}
    assert report["retry_turns"] == 4
    assert report["questions_with_retries"] == {"count": 2, "total": 3, "rate": 2 / 3}
    assert report["stop_reasons"] == {"answered": 1, "timeout": 1, "max_turns": 1}


def test_raw_json_errors_include_recovered_periods_and_distinguish_rejections(samples, tmp_path):
    answer = '{"action":"answer","value":0}'
    row = scripted_row(samples[0], answer + answer, answer + ".")
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [row])
    report = summarize(path)
    assert report["invalid_json"] == {"count": 2, "total": 2, "rate": 1.0}
    assert report["normalized_trailing_period"]["count"] == 1
    assert report["json_rejections"]["count"] == 1
    assert report["retry_turns"] == 1
    assert report["stop_reasons"] == {"answered": 1}


def test_no_reply_or_tools_has_no_rate(samples, tmp_path):
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [scripted_row(samples[0], TimeoutError())])
    report = summarize(path)
    assert report["invalid_json"] == report["tool_failures"] == {"count": 0, "total": 0, "rate": None}


def test_period_does_not_hide_forbidden_or_invalid_actions(samples, tmp_path):
    row = scripted_row(samples[0], '{"action":"read_text","image_id":0}.',
                       '{"action":"answer","value":true}.', '{"action":"answer","value":0}')
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [row])
    report = summarize(path)
    assert report["invalid_json"]["count"] == 2
    assert report["json_rejections"]["count"] == report["normalized_trailing_period"]["count"] == 0
    assert report["forbidden_actions"]["count"] == report["invalid_fields"]["count"] == 1
    assert report["rejected_tool_requests"] == 1 and report["tool_failures"]["total"] == 0


@pytest.mark.parametrize("issue", ["duplicate", "config", "model", "tool", "flag", "disallowed"])
def test_report_rejects_unverified_counts(samples, tmp_path, issue):
    row = scripted_row(samples[0], '{"action":"zoom","image_id":0,"factor":2}')
    if issue == "config":
        row["config"] = "A"
    if issue in ("model", "tool"):
        row[f"num_{issue}_calls"] = 0
    if issue == "flag":
        row["trace"]["turns"][0]["tool"]["executed"] = False
    if issue == "disallowed":
        row["trace"]["turns"][0]["tool"]["name"] = "read_text"
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [row, row] if issue == "duplicate" else [row])
    with pytest.raises(ValueError):
        summarize(path)
