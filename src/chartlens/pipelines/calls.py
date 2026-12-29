"""Call log shared by A and D: one entry in `trace["events"]` per model or tool call.

The entry is added before the call, so a call that raises is still counted.
"""

from __future__ import annotations

from chartlens.model.remote import ServerUnavailable
from chartlens.runner import empty_cuda_cache


def ask_model(model, image, prompt: str, events: list[dict]) -> tuple[str | None, dict | None]:
    """Return (raw reply, None), or (None, failure fields) if the call raised.
    A lost server is not a model failure: it propagates and stops the run."""
    event = {"type": "model"}
    events.append(event)
    try:
        raw = model.ask(image, prompt)
    except ServerUnavailable:
        raise
    except Exception as e:
        reason = "model_error"
        if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
            reason = "timeout"
        elif type(e).__name__ == "OutOfMemoryError":
            empty_cuda_cache()
            reason = "oom"
        event.update(status=reason, error=repr(e))
        return None, {"stop_reason": reason, "error": repr(e)}
    event.update(status="ok", raw_output=raw)
    return raw, None


def count_calls(events: list[dict]) -> dict:
    return {
        "num_model_calls": sum(e["type"] == "model" for e in events),
        "num_tool_calls": sum(e["type"] == "tool" and e["executed"] for e in events),
    }
