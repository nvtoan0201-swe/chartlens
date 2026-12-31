"""Per-question TV3 state for the tool-using agent."""

import math


# Only these model arguments are accepted. The agent supplies live objects.
FIELDS = {
    "read_text": {"image_id"},
    "get_color": {"series"},
    "locate_bar": {"category"},
    "read_value_label": set(),
    "measure_value": set(),
}
FALLBACK = ("missing", "ambiguous")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


class VisionState:
    def __init__(self, tools, settings):
        self.tools = tools
        self.ocr_options = {} if settings is None else {"settings": settings}
        self.ocr = self.color = self.bar = self.label_status = None

    def validate(self, command):
        action = command["action"]
        if set(command) != {"action", *FIELDS[action]}:
            raise ValueError(f"Invalid fields for {action}. Expected {sorted(FIELDS[action])}.")
        if action == "read_text":
            return  # The shared validator checks the view ID.
        if self.ocr is None:
            raise ValueError("Call read_text first.")
        if action == "get_color":
            if not isinstance(command["series"], str) or not command["series"].strip():
                raise ValueError("series must be a nonempty string")
        elif action == "locate_bar":
            category = command["category"]
            if not ((isinstance(category, str) and category.strip()) or _number(category)):
                raise ValueError("category must be a nonempty string or a finite number")
        elif self.bar is None:
            raise ValueError("Call locate_bar first.")
        elif action == "measure_value" and self.label_status not in FALLBACK:
            raise ValueError("Measure only after a missing or ambiguous printed label.")

    def execute(self, command, views):
        action = command["action"]
        image = views[0].image
        # Invalidate dependent results even if a replacement lookup fails.
        if action == "read_text":
            self.ocr = self.color = self.bar = self.label_status = None
            view = views[command["image_id"]]
            if command["image_id"] == 0:
                self.ocr = self.tools.read_text(image, **self.ocr_options)
            else:
                self.ocr = self.tools.read_text(view.image, to_original=view.to_original, **self.ocr_options)
            return list(self.ocr)
        if action == "get_color":
            self.color = self.bar = self.label_status = None
            self.color = self.tools.get_color(image, self.ocr, command["series"])
            return self.color
        if action == "locate_bar":
            self.bar = self.label_status = None
            self.bar = self.tools.locate_bar(image, self.ocr, command["category"], self.color)
            return self.bar.to_dict()
        if action == "read_value_label":
            self.label_status = None
            label = self.tools.read_value_label(image, self.ocr, self.bar)
            status = label["status"]
            if status == "success":
                if not _number(label.get("value")):
                    raise ValueError("A successful label needs a finite value.")
            elif status not in FALLBACK or "value" in label:
                raise ValueError("Invalid label result.")
            self.label_status = status
            return label
        if action == "measure_value":
            value = self.tools.measure_value(image, self.ocr, self.bar)
            if not _number(value):
                raise ValueError("Invalid measurement.")
            return value
        raise ValueError(f"Unknown tool: {action}")
