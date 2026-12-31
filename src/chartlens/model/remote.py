"""Client for a shared Qwen server (`python -m chartlens.serve`), same interface as QwenVL.

    export CHARTLENS_URL=https://xxxx.trycloudflare.com
    export CHARTLENS_TOKEN=...
    python -m chartlens.run --pipeline A --split dev

Lets machines without a GPU call one model loaded on a Colab GPU.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

from PIL import Image

from chartlens.model.qwen import ChatModel, _to_pil

RETRY_STATUS = {502, 503, 504, 524, 530}  # tunnel/gateway hiccups and Cloudflare's 100 s timeout (524)


class OutOfMemoryError(RuntimeError):
    """Server ran out of GPU memory; the runner records these as stop_reason "oom"."""


class ServerUnavailable(ConnectionError):
    """The server cannot be reached after all retries. The runner stops instead of
    recording a failure, so the remaining questions are run after a redeploy."""


class RemoteQwenVL(ChatModel):
    def __init__(self, url: str, token: str, timeout: float = 300, retries: int = 3,
                 expected_model: dict | None = None):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self.num_calls = 0
        self.total_model_time_s = 0.0
        self.info = self._request("GET", "/health")
        if expected_model is not None and self.info["model"] != expected_model:
            raise ValueError(
                "Server model settings differ from your config['model'].\n"
                f"server: {self.info['model']}\nlocal:  {expected_model}"
            )

    @classmethod
    def from_config(cls, cfg: dict) -> "RemoteQwenVL":
        server = cfg.get("server") or {}
        url = server.get("url") or os.environ.get("CHARTLENS_URL")
        token = os.environ.get("CHARTLENS_TOKEN")
        if not url or not token:
            raise SystemExit("Set CHARTLENS_URL and CHARTLENS_TOKEN to the shared server's URL and token")
        return cls(url, token, server.get("timeout", 300), server.get("retries", 3),
                   expected_model=cfg["model"])

    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        out = self._request("POST", "/chat", {
            "messages": encode_messages(messages), "max_new_tokens": max_new_tokens,
        })
        self.num_calls += 1
        self.total_model_time_s += out["model_time_s"]
        return out["text"]

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "chartlens",  # Cloudflare may block the default urllib agent
        })
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 507:
                    raise OutOfMemoryError(detail) from e
                if e.code not in RETRY_STATUS or attempt == self.retries:
                    message = f"server returned {e.code}: {detail}"
                    if e.code == 524:
                        raise TimeoutError(message) from e
                    if e.code in RETRY_STATUS:
                        raise ServerUnavailable(message) from e
                    raise RuntimeError(message) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.retries:
                    if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                        raise
                    raise ServerUnavailable(f"cannot reach {self.url}: {e}") from e
            time.sleep(5 * 2 ** attempt)
        raise AssertionError("unreachable")


def encode_messages(messages: list[dict]) -> list[dict]:
    """Replace image items (PIL or local path) with base64 PNG for JSON transport."""
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            content = [
                {**item, "image": encode_image(_to_pil(item["image"]))} if item.get("type") == "image" else item
                for item in content
            ]
        out.append({**m, "content": content})
    return out


def decode_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            content = [
                {**item, "image": decode_image(item["image"])} if item.get("type") == "image" else item
                for item in content
            ]
        out.append({**m, "content": content})
    return out


def encode_image(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_image(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
