"""Tests for LLMClient.extract with a stub API client: no network, no cost."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field, ValidationError

from cost_logger import load_calls
from llm_client import LLMClient, RefusedError, TruncatedError


class City(BaseModel):
    name: str
    population: int = Field(ge=0)


def fake_reply(text: str, stop_reason: str = "end_turn"):
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_creation_input_tokens=None,
        cache_read_input_tokens=None,
    )
    return SimpleNamespace(
        model="claude-haiku-5-5",
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=usage,
    )


class StubMessages:
    def __init__(self, reply):
        self.reply = reply
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.reply


def make_llm(tmp_path, reply):
    messages = StubMessages(reply)
    llm = LLMClient(
        log_path=tmp_path / "calls.jsonl", client=SimpleNamespace(messages=messages)
    )
    return llm, messages


def test_extract_returns_validated_object_and_logs(tmp_path):
    llm, messages = make_llm(
        tmp_path, fake_reply('{"name": "Pune", "population": 7000000}')
    )

    city = llm.extract("Pune has about 7 million people.", City)

    assert city == City(name="Pune", population=7_000_000)
    fmt = messages.kwargs["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["properties"]) == {"name", "population"}
    [logged] = load_calls(tmp_path / "calls.jsonl")
    assert logged.mode == "extract"


def test_refusal_is_logged_then_raised(tmp_path):
    llm, _ = make_llm(tmp_path, fake_reply("", stop_reason="refusal"))
    with pytest.raises(RefusedError):
        llm.extract("...", City)
    assert len(load_calls(tmp_path / "calls.jsonl")) == 1


def test_truncated_json_is_logged_then_raised(tmp_path):
    llm, _ = make_llm(tmp_path, fake_reply('{"name": "Pu', stop_reason="max_tokens"))
    with pytest.raises(TruncatedError):
        llm.extract("...", City)
    assert len(load_calls(tmp_path / "calls.jsonl")) == 1


def test_rule_the_api_cannot_enforce_fails_validation_after_logging(tmp_path):
    # ge=0 is checked by pydantic here, not by the API.
    llm, _ = make_llm(tmp_path, fake_reply('{"name": "Pune", "population": -5}'))
    with pytest.raises(ValidationError):
        llm.extract("...", City)
    assert len(load_calls(tmp_path / "calls.jsonl")) == 1
