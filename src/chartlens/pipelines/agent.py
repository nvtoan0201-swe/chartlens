"""A single bounded agent loop for crop/zoom (C) and additional TV3 tools (B)."""

from __future__ import annotations

import json
import math
import time
from hashlib import sha256
from pathlib import Path

from chartlens import prompts
from chartlens.model.remote import ServerUnavailable
from chartlens.pipelines.vision import FIELDS, VisionState
from chartlens.runner import empty_cuda_cache
from chartlens.schema import Sample
from chartlens.views import View


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(token):
    raise ValueError(f"{token} is not a JSON number")


def _validate(command, views: list[View], limits: dict, vision: VisionState | None = None) -> None:
    if not isinstance(command, dict) or not isinstance(command.get("action"), str):
        raise ValueError("expected a JSON object with an action")
    action = command["action"]
    if action == "answer":
        value = command.get("value")
        if (set(command) != {"action", "value"} or type(value) not in (int, float)
                or not math.isfinite(value)):
            raise ValueError("answer requires exactly one finite numeric value")
        return
    if action in ("crop", "zoom"):
        param = "box" if action == "crop" else "factor"
        if set(command) != {"action", "image_id", param}:
            raise ValueError(f"{action} requires exactly image_id and {param}")
    elif vision is not None and action in FIELDS:
        vision.validate(command)
        if action != "read_text":
            return
    else:
        raise PermissionError("Unknown tool." if vision else "only crop, zoom and answer are allowed")
    image_id = command["image_id"]
    if type(image_id) is not int or not 0 <= image_id < len(views):
        raise ValueError(f"image_id must be an integer from 0 to {len(views) - 1}")
    if action != "read_text":
        views[image_id].validate(command, limits)


def _message(text: str, view: View | None = None) -> dict:
    content = []
    if view is not None:
        content.append({"type": "image", "image": view.image})
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


class CropZoomAgent:
    name = "C"
    prompt = prompts.CROP_ZOOM

    def _new_vision(self) -> VisionState | None:
        return None

    def __init__(self, model, limits: dict, artifact_dir: str | Path | None = None):
        for key in ("max_turns", "max_zoom", "max_pixels"):
            if type(limits[key]) is not int or limits[key] < (2 if key == "max_zoom" else 1):
                raise ValueError(f"invalid agent.{key}")
        timeout = limits["timeout_s"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid agent.timeout_s")
        if type(limits.get("allow_trailing_period", False)) is not bool:
            raise ValueError("invalid agent.allow_trailing_period")
        self.model = model
        self.limits = limits
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None

    def _save(self, view: View, qid: str, image_id: int) -> str | None:
        if self.artifact_dir is None:
            return None
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        # Question IDs can include separators or characters invalid in Windows paths.
        key = sha256(str(qid).encode("utf-8")).hexdigest()[:16]
        path = self.artifact_dir / f"{key}_view_{image_id}.png"
        view.image.save(path)
        return str(path)

    def __call__(self, sample: Sample) -> dict:
        deadline = time.monotonic() + self.limits["timeout_s"]
        try:
            original = View(sample.load_image())
        except Exception as exc:
            return {
                "prediction": None, "stop_reason": "input_error", "error": repr(exc),
                "num_model_calls": 0, "num_tool_calls": 0,
                "trace": {"stage": "load_image", "turns": []},
            }
        vision = self._new_vision()
        views = [original]
        turns = []
        result = {
            "prediction": None, "raw_output": None, "num_model_calls": 0, "num_tool_calls": 0,
            "trace": {"original": original.metadata(0), "turns": turns},
        }
        prompt = self.prompt.format(
            question=sample.question, width=original.image.width, height=original.image.height,
            max_zoom=self.limits["max_zoom"],
        )
        messages = []
        observation, pending_view = prompt, original
        previous_image_message = None
        budget = self.limits["max_turns"]

        for index in range(budget):
            if time.monotonic() >= deadline:
                return {**result, "stop_reason": "timeout"}
            remaining = budget - index
            hint = "Last turn. Answer now." if remaining == 1 else f"{remaining} turns left."
            message = _message(f"{observation}\n{hint}\n{prompts.AGENT_REPLY}", pending_view)
            # Limit each request to the original and the latest view. Keep textual
            # history and all local views so earlier image IDs can still be selected.
            if pending_view is not None and index > 0:
                if previous_image_message is not None:
                    previous_image_message["content"] = previous_image_message["content"][1:]
                previous_image_message = message
            messages.append(message)

            # The TV1 auditor must count the call even if chat raises before returning text.
            turn = {"type": "turn", "turn": index + 1, "executed": False}
            turns.append(turn)
            result["num_model_calls"] += 1
            try:
                raw = self.model.chat(messages)
                if not isinstance(raw, str):
                    raise TypeError("Expected a text reply from the model")
                raw.encode("utf-8")  # Check that the raw reply can be recorded.
            except ServerUnavailable:
                raise  # Let TV2 stop and resume this ID after the server is back.
            except Exception as exc:
                reason = "model_error"
                if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                    reason = "timeout"
                elif type(exc).__name__ == "OutOfMemoryError":
                    empty_cuda_cache()
                    reason = "oom"
                turn.update(status=reason, error=repr(exc))
                return {**result, "stop_reason": reason, "error": repr(exc)}
            turn["raw_output"] = result["raw_output"] = raw
            if time.monotonic() >= deadline:
                turn["status"] = "timeout"
                return {**result, "stop_reason": "timeout"}

            observation, new_view = self._step(raw, turn, views, vision)
            if turn["executed"]:
                result["num_tool_calls"] += 1
            if turn["status"] == "answered":
                return {**result, "prediction": float(turn["command"]["value"]), "stop_reason": "answered"}
            # Keep the original reply in the trace, but avoid demonstrating a stray period again.
            history = json.dumps(turn["command"], ensure_ascii=False) if "normalization" in turn else raw
            messages.append({"role": "assistant", "content": history})
            if new_view is not None:
                image_id = len(views)
                views.append(new_view)
                turn["result"] = new_view.metadata(image_id)
                try:
                    turn["artifact"] = self._save(new_view, sample.qid, image_id)
                except OSError as exc:
                    turn["artifact_error"] = repr(exc)
            pending_view = new_view
            turn["observation"] = observation

        return {**result, "stop_reason": "timeout" if time.monotonic() >= deadline else "max_turns"}

    def _step(self, raw: str, turn: dict, views: list[View],
              vision: VisionState | None) -> tuple[str, View | None]:
        """Classify malformed JSON, invalid arguments, denials and execution errors separately."""
        text = raw.rstrip(" \t\r\n")
        trailing_period = self.limits.get("allow_trailing_period", False) and text.endswith("}.")
        if trailing_period:
            text = text[:-1]
        try:
            command = json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
            if "\\u" in text:
                # JSON can decode a lone surrogate that would break the UTF-8 trace writer.
                json.dumps(command, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            turn["status"] = "invalid_action"
            return "Invalid Unicode escape. Use the original chart text.", None
        except (ValueError, RecursionError) as exc:
            turn["status"] = "invalid_json"
            if isinstance(exc, json.JSONDecodeError) and exc.msg == "Extra data":
                return "Extra output after JSON. Nothing ran. Choose one answer or one tool, never both.", None
            return "Invalid JSON. Return one JSON object with unique keys.", None

        action = command.get("action") if isinstance(command, dict) else None
        if isinstance(action, str) and action and action != "answer":
            turn["tool"] = {"name": action, "executed": False}
        try:
            _validate(command, views, self.limits, vision)
        except PermissionError as exc:
            turn["status"] = "forbidden"
            return str(exc), None
        except (ValueError, OverflowError) as exc:
            turn["status"] = "invalid_action"
            return str(exc), None

        turn["command"] = command
        if trailing_period:
            turn["normalization"] = "trailing_period"
        if command["action"] == "answer":
            turn["status"] = "answered"
            return "", None

        # Keep the legacy flag in sync with TV1, including calls that raise.
        turn["executed"] = turn["tool"]["executed"] = True
        try:
            if vision is not None and action in FIELDS:
                if action == "measure_value":
                    turn["fallback_reason"] = vision.label_status
                result = vision.execute(command, views)
                # Freeze a JSON snapshot, never replace live OCR geometry or the Bar.
                text = json.dumps(result, ensure_ascii=False, allow_nan=False)
                turn["result"] = json.loads(text)
                if action == "measure_value" or (
                    action == "read_value_label" and vision.label_status == "success"
                ):
                    turn["value_source"] = action
                turn["status"] = "tool_ok"
                return f"{action}: {text}", None
            view = views[command["image_id"]].apply(command)
        except Exception as exc:
            turn.update(status="tool_error", error=repr(exc))
            if getattr(exc, "boxes", None):
                turn["boxes"] = exc.boxes
            return f"{action} failed: {exc}. Try again or answer.", None
        turn["status"] = "tool_ok"
        return f"Image {len(views)}: {view.image.width}x{view.image.height} pixels.", view


class VisionAgent(CropZoomAgent):
    name = "B"
    prompt = prompts.WITH_VISION

    def __init__(self, model, limits, tools, settings, artifact_dir=None):
        super().__init__(model, limits, artifact_dir)
        bind = getattr(tools, "with_settings", None)
        if bind is not None:
            tools = bind(settings)
            settings = None  # TV3 captured the settings for this run.
        for name in FIELDS:
            if not callable(getattr(tools, name, None)):
                raise ValueError(f"Pipeline B needs a callable {name}.")
        self.tools = tools
        self.settings = settings

    def _new_vision(self) -> VisionState:
        return VisionState(self.tools, self.settings)
