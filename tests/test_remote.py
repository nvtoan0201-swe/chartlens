import io
import urllib.error

import pytest
from PIL import Image

from chartlens.model import remote
from chartlens.model.remote import OutOfMemoryError, RemoteQwenVL, ServerUnavailable, decode_image, encode_image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from chartlens.serve import create_app  # noqa: E402

MODEL_CFG = {"name": "Qwen/Qwen2.5-VL-3B-Instruct", "max_pixels": 1003520}


class EchoModel:
    """Server-side fake: reports what it received."""

    num_calls = 0

    def chat(self, messages, max_new_tokens=None):
        if messages[0]["content"][1]["text"] == "oom":
            raise type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
        self.num_calls += 1
        image = messages[0]["content"][0]["image"]
        return f"{type(image).__name__} {image.size} {max_new_tokens}"


def connect(monkeypatch, token="secret", expected_model=MODEL_CFG, server_model=None):
    http = TestClient(create_app(server_model or EchoModel(), "secret", MODEL_CFG))

    def request(self, method, path, payload=None):
        resp = http.request(method, path, json=payload, headers={"Authorization": f"Bearer {self.token}"})
        if resp.status_code == 507:
            raise OutOfMemoryError(resp.text)
        if resp.status_code != 200:
            raise RuntimeError(f"server returned {resp.status_code}")
        return resp.json()

    monkeypatch.setattr(RemoteQwenVL, "_request", request)
    return RemoteQwenVL("http://test", token, expected_model=expected_model)


def test_image_roundtrip():
    img = Image.new("RGB", (5, 7), (10, 20, 30))
    assert decode_image(encode_image(img)).getpixel((0, 0)) == (10, 20, 30)


def test_remote_chat_sends_images(monkeypatch, tmp_path):
    model = connect(monkeypatch)
    assert model.ask(Image.new("RGB", (40, 30)), "q", max_new_tokens=8) == "Image (40, 30) 8"
    path = tmp_path / "chart.png"
    Image.new("RGB", (12, 9)).save(path)
    assert model.ask(path, "q") == "Image (12, 9) None"  # local paths are uploaded, not sent as paths
    assert model.num_calls == 2 and model.total_model_time_s >= 0


def test_remote_rejects_bad_token_and_mismatched_model(monkeypatch):
    with pytest.raises(RuntimeError, match="401"):
        connect(monkeypatch, token="wrong")
    with pytest.raises(ValueError, match="differ"):
        connect(monkeypatch, expected_model={**MODEL_CFG, "max_pixels": 1})


def test_remote_oom_is_reported_as_oom(monkeypatch, samples, tmp_path):
    from chartlens.io import read_jsonl
    from chartlens.runner import run_pipeline

    model = connect(monkeypatch)
    run_pipeline(lambda s: {"raw_output": model.ask(s.load_image(), "oom")}, "A", samples[:1], tmp_path, model=model)
    record = next(read_jsonl(tmp_path / "predictions.jsonl"))
    assert record["stop_reason"] == "oom" and record["model_time_s"] == 0.0


def test_from_config_reads_url_and_token_from_env(monkeypatch):
    seen = {}
    monkeypatch.setattr(RemoteQwenVL, "__init__", lambda self, url, token, *a, **kw: seen.update(url=url, token=token))
    cfg = {"model": MODEL_CFG, "server": {"url": None}}
    monkeypatch.delenv("CHARTLENS_URL", raising=False)
    monkeypatch.setenv("CHARTLENS_TOKEN", "t")
    with pytest.raises(SystemExit, match="CHARTLENS_URL"):
        RemoteQwenVL.from_config(cfg)
    monkeypatch.setenv("CHARTLENS_URL", "https://x.trycloudflare.com")
    RemoteQwenVL.from_config(cfg)
    assert seen == {"url": "https://x.trycloudflare.com", "token": "t"}


def test_agent_cli_remote_roundtrip_and_resume(tmp_path, monkeypatch):
    """Run the real CLI, transport codecs, FastAPI handlers and runner without a GPU."""
    from pathlib import Path

    from chartlens import run
    from chartlens.io import read_jsonl, write_jsonl

    class ScriptedQwen:
        num_calls = 0
        received = []

        def chat(self, messages, max_new_tokens=None):
            self.received.append([item["image"] for m in messages if m["role"] == "user"
                                  for item in m["content"] if item["type"] == "image"])
            self.num_calls += 1
            return [
                '{"action":"crop","image_id":0,"box":[5,10,25,20]}',
                '{"action":"zoom","image_id":1,"factor":2}',
                '{"action":"answer","value":42}',
            ][self.num_calls - 1]

    server = ScriptedQwen()
    client = connect(monkeypatch, server_model=server)
    monkeypatch.setattr(run, "load_model", lambda cfg: client)
    config = Path("configs/default.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    chart = Image.new("RGB", (50, 40), "white")
    chart.paste("blue", (5, 10, 25, 20))
    chart.save("chart.png")
    write_jsonl("questions.jsonl", [
        {"qid": "test-1", "split": "dev", "image": "chart.png", "question": "Giá trị cột xanh?"},
    ])
    args = ["--pipeline", "C", "--config", str(config), "--split", "dev", "--set",
            "data.questions=questions.jsonl", "data.image_root=.", "run.save_artifacts=false",
            "agent.max_turns=3"]
    summary = run.main(args)
    assert summary["stop_reasons"] == {"answered": 1}
    assert summary["total_model_calls"] == 3 and summary["total_tool_calls"] == 2
    assert [[im.size for im in group] for group in server.received] == [
        [(50, 40)], [(50, 40), (20, 10)], [(50, 40), (40, 20)]]
    assert server.received[-1][-1].getpixel((3, 3)) == (0, 0, 255)
    assert run.main(args) == summary and server.num_calls == 3
    directory = Path("runs/C_dev")
    assert not (directory / "artifacts").exists()
    record, = read_jsonl(directory / "predictions.jsonl")
    assert record["qid"] == "test-1" and record["config"] == "C" and record["prediction"] == 42
    assert len(record["trace"]["turns"]) == 3
    with pytest.raises(SystemExit, match="agent"):
        run.main([*args[:-1], "agent.max_turns=4"])


def _client(retries=1):
    model = RemoteQwenVL.__new__(RemoteQwenVL)
    model.url, model.token, model.timeout, model.retries = "http://test", "t", 1, retries
    model.num_calls, model.total_model_time_s = 0, 0.0
    return model


@pytest.mark.parametrize("error, expected", [
    (urllib.error.URLError(ConnectionRefusedError()), ServerUnavailable),
    (ConnectionResetError(), ServerUnavailable),
    (502, ServerUnavailable),
    (530, ServerUnavailable),
    (524, TimeoutError),
    (TimeoutError(), TimeoutError),
    (urllib.error.URLError(TimeoutError()), (TimeoutError, urllib.error.URLError)),
    (500, RuntimeError),
])
def test_unreachable_server_differs_from_timeout_and_server_error(monkeypatch, error, expected):
    def urlopen(*args, **kwargs):
        if isinstance(error, int):
            raise urllib.error.HTTPError("http://test", error, "x", {}, io.BytesIO(b"detail"))
        raise error

    monkeypatch.setattr(remote.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    with pytest.raises(expected) as raised:
        _client()._request("POST", "/chat", {})
    assert isinstance(raised.value, ServerUnavailable) == (expected is ServerUnavailable)


def test_lost_server_stops_the_run_and_resumes(samples, tmp_path):
    from chartlens.io import read_jsonl
    from chartlens.pipelines import DirectAnswer
    from chartlens.runner import run_pipeline

    class Model:
        def __init__(self, *replies):
            self.replies = list(replies)

        def ask(self, image, prompt):
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    path = tmp_path / "run" / "predictions.jsonl"
    with pytest.raises(SystemExit, match="q1"):
        run_pipeline(DirectAnswer(Model("1", ServerUnavailable("gone"))), "A", samples, tmp_path / "run")
    assert [r["id"] for r in read_jsonl(path)] == ["q0"]
    run_pipeline(DirectAnswer(Model("2", "3")), "A", samples, tmp_path / "run")
    assert [(r["id"], r["prediction"]) for r in read_jsonl(path)] == [("q0", 1), ("q1", 2), ("q2", 3)]


def test_run_records_server_versions_on_every_start(monkeypatch, samples, tmp_path):
    from chartlens import run
    from chartlens.io import read_jsonl

    monkeypatch.setattr(run, "load_model", lambda cfg: connect(monkeypatch))
    args = ["--pipeline", "A", "--split", "dev", "--limit", "1", "--run-name", "r", "--set",
            f"data.questions={tmp_path / 'questions.jsonl'}", f"data.image_root={tmp_path / 'img'}",
            f"run.output_dir={tmp_path}"]
    run.main(args)
    run.main(args)
    rows = list(read_jsonl(tmp_path / "r" / "server.jsonl"))
    assert len(rows) == 2 and rows[0]["model"] == MODEL_CFG
    assert {"python", "torch", "transformers", "git_commit"} <= set(rows[0]["environment"])
    assert "secret" not in (tmp_path / "r" / "server.jsonl").read_text()
