"""Tests for the Weather schema alone: no API calls."""

from datetime import date, time

import pytest
from anthropic import transform_schema
from pydantic import ValidationError

from weather import Weather

GOOD = (
    '{"city": "Pune", "temperature": 27, "weather": "sunny", '
    '"date": "2026-12-16", "time": "15:00:00"}'
)


def test_parses_api_json_into_real_date_and_time():
    w = Weather.model_validate_json(GOOD)
    assert w.date == date(2026, 12, 16)
    assert w.time == time(15, 0, 0)


def test_shows_date_as_dd_mm_yyyy_and_time_as_hh_mm_ss():
    dumped = Weather.model_validate_json(GOOD).model_dump()
    assert dumped["date"] == "16-12-2026"
    assert dumped["time"] == "15:00:00"


def test_rejects_non_integer_temperature():
    with pytest.raises(ValidationError):
        Weather.model_validate_json(GOOD.replace("27", '"warm"'))


def test_rejects_missing_field():
    with pytest.raises(ValidationError):
        Weather.model_validate_json('{"city": "Pune", "temperature": 27}')


def test_schema_sent_to_api_has_all_fields_required():
    schema = transform_schema(Weather)
    assert set(schema["required"]) == {"city", "temperature", "weather", "date", "time"}
    assert schema["properties"]["date"]["format"] == "date"
    assert schema["properties"]["time"]["format"] == "time"
    assert "Celsius" in schema["properties"]["temperature"]["description"]
