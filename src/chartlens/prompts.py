"""Chart prompts. Freeze on the dev split together with decoding settings."""

DIRECT_ANSWER = (
    "Answer the question about the chart. "
    "Reply with a single number only, without units or explanation.\n"
    "Question: {question}"
)

KEYWORDS = (
    "You will extract keywords from a question about a bar chart. Do not answer it.\n"
    "Return JSON with two fields:\n"
    '- "series": the legend entry the question refers to, or null if the chart has no legend\n'
    '- "category": the axis label (group) the question refers to\n'
    'Example: "What is the value of Germany in 2010?" -> '
    '{{"series": "Germany", "category": "2010"}}\n'
    "Question: {question}\n"
    "JSON:"
)

CROP_ZOOM = (
    "Answer the chart question using only the supplied images. "
    "You may answer immediately or inspect a region first. "
    "Return exactly one JSON object per turn, without markdown or explanation.\n"
    'Answer: {{"action":"answer","value":number}}. Use the requested units, '
    "a decimal point, no percent sign, and no quotes around the number.\n"
    'Crop: {{"action":"crop","image_id":0,"box":[left,top,right,bottom]}}. '
    "Use integer pixels in the selected image, origin top left, right and bottom exclusive.\n"
    'Zoom: {{"action":"zoom","image_id":0,"factor":2}}. '
    "Use an integer factor from 2 to {max_zoom}. Each result has a new image_id. "
    "No other tools are allowed.\n"
    "Image 0: {width}x{height} pixels. Question: {question}"
)
