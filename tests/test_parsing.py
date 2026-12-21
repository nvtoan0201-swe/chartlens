import pytest

from chartlens.model.parsing import parse_keywords, parse_number


@pytest.mark.parametrize("text, expected", [
    ("42", 42.0),
    ("3.5", 3.5),
    ("-12.75", -12.75),
    ("−8", -8.0),
    ("1,234.5", 1234.5),
    ("45%", 45.0),
    ("12.", 12.0),
    ("The value of Malaysia in 2016 is 35.2.", 35.2),
    ("1e3", 1000.0),
    ("No answer", None),
    ("", None),
    (None, None),
])
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_parse_keywords():
    assert parse_keywords('{"series": "Malaysia", "category": "2016"}') == {"series": "Malaysia", "category": "2016"}
    assert parse_keywords('```json\n{"series": null, "category": 2016}\n```') == {"series": None, "category": "2016"}
    assert parse_keywords('{"series": "Malaysia"}') is None
    assert parse_keywords("not json") is None
