from chartlens.model.parsing import KeywordError, parse_number, read_keywords
from chartlens.model.qwen import ChatModel, QwenVL
from chartlens.model.remote import RemoteQwenVL


def load_model(cfg: dict) -> ChatModel:
    """Local model by default; `backend: remote` calls a shared `chartlens.serve` server."""
    if cfg.get("backend", "local") == "remote":
        return RemoteQwenVL.from_config(cfg)
    return QwenVL.from_config(cfg)


__all__ = ["ChatModel", "QwenVL", "RemoteQwenVL", "load_model", "parse_number",
           "read_keywords", "KeywordError"]
