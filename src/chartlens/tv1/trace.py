"""Check reported costs against executed calls without changing prediction logs."""


def _counter(row, key):
    names = (key, "num_" + key)
    values = [row[k] for k in names if k in row]
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError(f"Missing or invalid {key}")
    if len(set(values)) != 1:
        raise ValueError(f"Conflicting {key} fields")
    return values[0]


def _fixed_calls(row, trace):
    """Reconstruct the current D path, including the call that raised an error."""
    if "keywords" not in trace or row.get("raw_output") is None:
        raise ValueError("Incomplete D trace")
    reason = row.get("stop_reason") or ""
    if trace["keywords"] is None and reason == "keyword_parse_failed":
        return 1, 0
    if not isinstance(trace["keywords"], dict):
        raise ValueError("Invalid keyword step")
    steps = [("read_text", "ocr")]
    if trace["keywords"].get("series") is not None:
        steps.append(("legend_color", "color"))
    steps += [("find_bar", "bar"), ("measure_value", None)]
    for calls, (step, output) in enumerate(steps, 1):
        if reason in (f"not_found:{step}", f"tool_error:{step}", f"not_implemented:{step}"):
            return 1, calls
        if output and output not in trace:
            raise ValueError(f"Missing D step {step}")
    if reason != "answered":
        raise ValueError("Unknown D stop reason")
    return 1, len(steps)


def _observed(row, config):
    trace = row.get("trace")
    if config == "A" and trace in (None, {}) and row.get("raw_output") is not None:
        return 1, 0
    if isinstance(trace, dict):
        if "events" in trace and "turns" in trace:
            raise ValueError("Ambiguous trace format")
        if config == "D" and "keywords" in trace and "events" not in trace and "turns" not in trace:
            return _fixed_calls(row, trace)
        trace = trace.get("events", trace.get("turns"))
    if not isinstance(trace, list) or not trace:
        raise ValueError("Missing or empty trace")
    models = tools = 0
    for event in trace:
        if not isinstance(event, dict):
            raise ValueError("Invalid trace entry")
        kind = event.get("type", event.get("kind"))
        if kind in ("model", "model_call"):
            if event.get("tool") or "executed" in event:
                raise ValueError("Use a turn or a separate tool event for a tool request")
            models += 1
            continue
        if kind in ("tool", "tool_call"):
            tool = event
        elif kind == "turn" or (kind is None and "raw_output" in event):
            models += 1
            tool = event.get("tool")
            if tool is None:
                continue
            if isinstance(tool, str):
                tool = event
        else:
            raise ValueError("Unknown trace entry")
        if not isinstance(tool, dict) or type(tool.get("executed")) is not bool:
            raise ValueError("Tool needs an explicit executed flag")
        if tool["executed"]:
            name = tool.get("name", tool.get("tool"))
            if config == "C" and name not in ("crop", "zoom"):
                raise ValueError("C executed an unknown or disallowed tool")
            tools += 1
    if not models:
        raise ValueError("No model call in trace")
    if config == "A" and (models, tools) != (1, 0):
        raise ValueError("A expects one model call and no tools")
    return models, tools


def audit_calls(row, config):
    """Return only verified costs. Keep every question in the accuracy denominator."""
    try:
        reported = _counter(row, "model_calls"), _counter(row, "tool_calls")
        observed = _observed(row, config)
        if reported != observed:
            raise ValueError(f"Reported model/tool {reported}, observed {observed}")
    except ValueError as error:
        return None, None, str(error)
    return observed[0], observed[1], None
