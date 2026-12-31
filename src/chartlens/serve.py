"""Serve the shared Qwen model over HTTP (run on the host's Colab GPU).

    export CHARTLENS_TOKEN=<shared secret>
    python -m chartlens.serve --port 8000

Endpoints (all need `Authorization: Bearer <token>`):
    GET  /health  -> model settings, library versions and GPU memory
    POST /chat    {"messages": [...], "max_new_tokens": int|null} -> {"text", "model_time_s"}

Requests are processed one at a time (one T4), so `model_time_s` is pure generation
time without queueing or network. See notebooks/chartlens_server.ipynb for the tunnel.
"""

import argparse
import os
import secrets
import threading
import time

from chartlens.config import load_config
from chartlens.model.remote import decode_messages
from chartlens.runner import empty_cuda_cache, environment, gpu_memory


def create_app(model, token: str, model_cfg: dict):
    from fastapi import Depends, FastAPI, Header, HTTPException
    from pydantic import BaseModel

    class ChatRequest(BaseModel):
        messages: list[dict]
        max_new_tokens: int | None = None

    def check_token(authorization: str = Header(default="")):
        if not secrets.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "invalid token")

    app = FastAPI(title="chartlens", dependencies=[Depends(check_token)])
    lock = threading.Lock()
    env = environment()

    @app.get("/health")
    def health():
        return {"model": model_cfg, "num_calls": model.num_calls, "environment": env, **gpu_memory()}

    @app.post("/chat")
    def chat(req: ChatRequest):
        messages = decode_messages(req.messages)
        with lock:
            start = time.perf_counter()
            try:
                text = model.chat(messages, max_new_tokens=req.max_new_tokens)
            except Exception as e:
                if type(e).__name__ == "OutOfMemoryError":
                    empty_cuda_cache()
                    raise HTTPException(507, f"GPU out of memory: {e}")
                raise HTTPException(500, repr(e))
            elapsed = time.perf_counter() - start
        return {"text": text, "model_time_s": round(elapsed, 3)}

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)

    token = os.environ.get("CHARTLENS_TOKEN")
    if not token:
        token = secrets.token_urlsafe(16)
        print(f"CHARTLENS_TOKEN not set, generated: {token}", flush=True)

    import uvicorn

    from chartlens.model.qwen import QwenVL

    cfg = load_config(args.config, args.set)
    model = QwenVL.from_config(cfg)
    print("Model loaded:", gpu_memory(), flush=True)
    uvicorn.run(create_app(model, token, cfg["model"]), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
