import pytest

from chartlens.model.parsing import parse_keywords, parse_number


@pytest.mark.parametrize("text, expected", [
    ("42", 42.0),
    ("3.5", 3.5),
    ("-12.75", -12.75),
    ("−8", -8.0),
    ("1,234.5", 1234.5),
    ("1.234,5", 1234.5),
    ("-3,5", -3.5),
    ("6,2%", 6.2),
    ("1.234", 1.234),
    ("0,062", 0.062),
    ("Năm 2016, đáp án là 6,2.", 6.2),
    ("10 hoặc 20", None),
    ("1e999", None),
    ("NaN", None),
    ("1,2,3", None),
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


def test_source_decimal_convention():
    assert parse_number("1.234", decimal_mark=",") == 1234
    assert parse_number("1,234", decimal_mark=",") == 1.234


@pytest.mark.parametrize("raw", [
    '{"category":true,"series":null}', '{"category":"2016","series":["A"]}',
    '{"category":"2016"}', '{"category":"2016","category":"2018","series":null}',
])
def test_invalid_keyword_fields(raw):
    assert parse_keywords(raw) is None
