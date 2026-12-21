"""Prompts for A and D. Freeze on the dev split together with decoding settings."""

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
