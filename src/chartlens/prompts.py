"""Chart prompts. Freeze on the dev split together with decoding settings."""

DIRECT_ANSWER = (
    "Answer the question about the chart. "
    "Reply with a single number only, without units or explanation.\n"
    "Question: {question}"
)

KEYWORDS = (
    "You will extract keywords from a question about a bar chart. Do not answer it.\n"
    "Look at the image to decide which name is which:\n"
    '- "series": the name in the question that is printed in the legend, next to a color box. '
    "Use null if the chart has no legend\n"
    '- "category": the name in the question that is printed along the axis, '
    "next to a bar or a group of bars\n"
    "Either one can be a month, a year, a product or a place. Copy the names as printed in the chart.\n"
    'Return only JSON: {{"series": ..., "category": ...}}\n'
    "Question: {question}\n"
    "JSON:"
)

_AGENT = (
    "Answer the chart question using the supplied images. Choose ONE listed action per turn. "
    "Either answer now or request one tool and wait for its result. "
    "Use the formats below with your own values.\n"
    "Answer in the requested units as a number without quotes or a percent sign.\n"
    '{{"action":"answer","value":12.5}}\n'
    "Crop with integer pixels [left, top, right, bottom] in the selected image. "
    "The origin is top left. Right and bottom are exclusive.\n"
    '{{"action":"crop","image_id":0,"box":[10,20,110,90]}}\n'
    "Zoom by an integer from 2 to {max_zoom}. Each crop or zoom creates a new image ID.\n"
    '{{"action":"zoom","image_id":0,"factor":2}}\n'
)

_IMAGE = (
    "Image 0: {width}x{height} pixels. Question: {question}"
)

CROP_ZOOM = _AGENT + _IMAGE

WITH_VISION = _AGENT + (
    "Read text on a complete plot. This replaces earlier OCR and selections. "
    "Later tools use original coordinates.\n"
    '{{"action":"read_text","image_id":0}}\n'
    "For grouped bars only, select the series by legend name.\n"
    '{{"action":"get_color","series":"name"}}\n'
    "Select a bar using the latest OCR and color.\n"
    '{{"action":"locate_bar","category":"name"}}\n'
    "Read the printed value. A successful zero is valid.\n"
    '{{"action":"read_value_label"}}\n'
    "Measure from the axis only if the label is missing or ambiguous.\n"
    '{{"action":"measure_value"}}\n'
) + _IMAGE

AGENT_REPLY = (
    "Return exactly one JSON object. Stop at the closing brace. "
    "No trailing period, second action, markdown or explanation.\nJSON:"
)
