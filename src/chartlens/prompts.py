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
    "Answer the chart question using only the supplied images. "
    "You may answer immediately or inspect a region first. "
    "Return exactly one JSON object per turn, without markdown or explanation.\n"
    'Answer: {{"action":"answer","value":number}}. Use the requested units, '
    "a decimal point, no percent sign, and no quotes around the number.\n"
    'Crop: {{"action":"crop","image_id":0,"box":[left,top,right,bottom]}}. '
    "Use integer pixels in the selected image, origin top left, right and bottom exclusive.\n"
    'Zoom: {{"action":"zoom","image_id":0,"factor":2}}. '
    "Use an integer factor from 2 to {max_zoom}. Each result has a new image_id. "
)

_IMAGE = (
    "Image 0: {width}x{height} pixels. Question: {question}"
)

CROP_ZOOM = _AGENT + "No other tools are allowed.\n" + _IMAGE

WITH_VISION = _AGENT + (
    'OCR on a complete plot: {{"action":"read_text","image_id":0}}. '
    "This replaces earlier OCR and selections. Later tools use original coordinates.\n"
    'For grouped bars select a legend color: {{"action":"get_color","series":"name"}}. '
    "Skip this for a single series.\n"
    'Select a bar using the latest OCR and color: {{"action":"locate_bar","category":"name"}}.\n'
    'Read its printed value: {{"action":"read_value_label"}}. A successful zero is valid.\n'
    'Only if the label is missing or ambiguous, request {{"action":"measure_value"}}.\n'
    "Use a separate turn for each request. Finish with a numeric answer.\n"
) + _IMAGE
