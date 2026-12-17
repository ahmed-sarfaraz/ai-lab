"""The Weather schema: what we want back when extracting weather from text.

Only data shapes live here: no API calls, so it can be tested on its own.
"""

from datetime import date as Date
from datetime import time as Time

from pydantic import BaseModel, Field, field_serializer


class Weather(BaseModel):
    """Weather details extracted from a forecast or weather report."""

    city: str = Field(description="Name of the city the weather is for.")
    temperature: int = Field(
        description=(
            "Temperature in degrees Celsius. If the text uses another unit "
            "(such as Fahrenheit), convert it to Celsius. Round to the nearest "
            "whole number."
        )
    )
    weather: str = Field(
        description="Short free-text description of the conditions, e.g. 'sunny'."
    )
    date: Date = Field(description="Date the weather applies to.")
    time: Time = Field(description="Time of day the weather applies to.")

    # Stored as real date/time types; shown as dd-mm-yyyy and hh:mm:ss.
    @field_serializer("date")
    def _show_date(self, value: Date) -> str:
        return value.strftime("%d-%m-%Y")

    @field_serializer("time")
    def _show_time(self, value: Time) -> str:
        return value.strftime("%H:%M:%S")
