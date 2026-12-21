import pytest
from PIL import Image

from chartlens.model.remote import OutOfMemoryError, RemoteQwenVL, decode_image, encode_image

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


def connect(monkeypatch, token="secret", expected_model=MODEL_CFG):
    http = TestClient(create_app(EchoModel(), "secret", MODEL_CFG))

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
