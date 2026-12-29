"""Prompts for A and D. Freeze on the dev split together with decoding settings."""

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
