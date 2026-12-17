"""Extract structured weather data from a piece of text.

    uv run python extract_weather.py "Pune, 16 Dec 2026, 3 pm: 81°F and sunny."
    echo "some forecast text" | uv run python extract_weather.py

Prints the Weather object as JSON, or explains why the extraction failed.
Every call, failed or not, is cost-logged with mode "extract".
"""

import sys

from dotenv import load_dotenv
from pydantic import ValidationError

from llm_client import LLMClient, RefusedError, TruncatedError
from weather import Weather


def main() -> int:
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    if not text.strip():
        print("Give some weather text as an argument or on stdin.", file=sys.stderr)
        return 2

    load_dotenv()  # copies .env into the environment before the client is created
    llm = LLMClient()

    try:
        weather = llm.extract(text, Weather)
    except RefusedError:
        print("The model declined to extract this text.", file=sys.stderr)
        return 1
    except TruncatedError:
        print(
            "The reply was cut off (max_tokens); the JSON is incomplete.",
            file=sys.stderr,
        )
        return 1
    except ValidationError as e:
        print(f"The reply didn't match the Weather schema:\n{e}", file=sys.stderr)
        return 1
    finally:
        if llm.extract_log.calls:
            print(f"  {llm.extract_log.calls[-1].line()}", file=sys.stderr)

    print(weather.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
