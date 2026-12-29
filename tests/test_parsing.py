import pytest

from chartlens.model.parsing import KeywordError, parse_number, read_keywords


@pytest.mark.parametrize("text, expected", [
    ("42", 42.0),
    ("3.5", 3.5),
    ("-12.75", -12.75),
    ("−8", -8.0),
    ("1,234.5", 1234.5),
    ("45%", 45.0),
    ("6,2", 6.2),
    ("-0,5%", -0.5),
    ("1.234,5", 1234.5),
    ("1,234", 1234.0),  # ambiguous: decimal dot, like the scorer's default
    ("1.234", 1.234),
    ("Đáp án là 6,2 tỷ đồng.", 6.2),
    ("12.", 12.0),
    ("The value of Malaysia in 2016 is 35.2.", 35.2),
    ("1e3", 1000.0),
    ("No answer", None),
    ("", None),
    (None, None),
])
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_read_keywords():
    assert read_keywords('{"series": "Malaysia", "category": "2016"}') == {"series": "Malaysia", "category": "2016"}
    assert read_keywords('```json\n{"series": null, "category": 2016}\n```') == {"series": None, "category": "2016"}


@pytest.mark.parametrize("text, reason", [
    (None, "keyword_json_invalid"),
    ("not json", "keyword_json_invalid"),
    ('{"series": "Malaysia", "category": }', "keyword_json_invalid"),
    ('{"series": "Malaysia"}', "keyword_schema_invalid"),
    ('{"category": "2016"}', "keyword_schema_invalid"),
    ('{"series": ["a", "b"], "category": "2016"}', "keyword_schema_invalid"),
    ('{"series": null, "category": " "}', "keyword_schema_invalid"),
    ('{"series": null, "category": true}', "keyword_schema_invalid"),
    ('{"series": null, "category": NaN}', "keyword_schema_invalid"),
])
def test_read_keywords_separates_syntax_and_schema_errors(text, reason):
    with pytest.raises(KeywordError) as error:
        read_keywords(text)
    assert error.value.reason == reason
