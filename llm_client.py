"""A reusable Claude client: one method per kind of request, every call cost-logged.

    llm = LLMClient()

    # One-shot structured output: text in, a validated pydantic object out.
    weather = llm.extract("It's 81°F and sunny in Pune...", Weather)

    # A conversation on a message thread, as a whole reply or streamed.
    chat = llm.start_chat(system="Keep replies short.")
    text = chat.send("Hi!")
    for chunk in chat.stream("Tell me more"):
        print(chunk, end="")

Every billed call goes through ConversationCost.record() with its mode, so the
log shows tokens, latency and cost per call and per mode.

This module has no side effects on import: it doesn't read .env or create an
API client until you build an LLMClient. Load .env in your script instead.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar

from anthropic import Anthropic, transform_schema
from pydantic import BaseModel

from cost_logger import DEFAULT_LOG, CallUsage, ConversationCost

DEFAULT_MODEL = "claude-haiku-5-5"
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(Exception):
    """A call succeeded at the HTTP level but its reply can't be used."""

    def __init__(self, message: str, reply):
        super().__init__(message)
        self.reply = reply


class RefusedError(LLMError):
    """The model declined (stop_reason == "refusal"). The call is still billed."""


class TruncatedError(LLMError):
    """The reply hit max_tokens before finishing, so it is incomplete."""


def _text_of(reply) -> str:
    return "".join(block.text for block in reply.content if block.type == "text")


def _ms_since(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


class LLMClient:
    """Holds the API client and settings shared by every kind of request."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = 1024,
        log_path: str | Path = DEFAULT_LOG,
        client: Anthropic | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.log_path = log_path
        # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
        self._client = client or Anthropic()
        # All one-shot calls from this client are logged as one "conversation".
        self.extract_log = ConversationCost(model, log_path)

    # -- mode: extract ------------------------------------------------------
    def extract(
        self,
        text: str,
        schema: type[SchemaT],
        *,
        instructions: str = "Extract the requested information from the text.",
        max_tokens: int | None = None,
    ) -> SchemaT:
        """One-shot structured output: return `text` parsed into an instance of `schema`.

        Raises RefusedError, TruncatedError, or pydantic.ValidationError (the JSON
        didn't fit the model's rules). The call is logged before any of these.
        """
        t0 = time.perf_counter()
        reply = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens or self.max_tokens,
            system=instructions,
            messages=[{"role": "user", "content": text}],
            # The SDK's transform_schema turns the pydantic class into the JSON
            # schema format the API accepts (rules it can't enforce move into
            # descriptions; pydantic still checks them below).
            output_config={
                "format": {"type": "json_schema", "schema": transform_schema(schema)}
            },
        )
        # Log first: every reply is billed, even one we can't use.
        self.extract_log.record(reply, _ms_since(t0), mode="extract")

        if reply.stop_reason == "refusal":
            raise RefusedError("The model declined to extract this text.", reply)
        if reply.stop_reason == "max_tokens":
            raise TruncatedError("Reply hit max_tokens; the JSON is incomplete.", reply)
        return schema.model_validate_json(_text_of(reply))

    # -- mode: chat / chat_stream ---------------------------------------------
    def start_chat(self, system: str | None = None) -> Chat:
        """Start a conversation. Each Chat has its own thread and cost tracker."""
        return Chat(self, system)


class Chat:
    """A multi-turn conversation on a message thread."""

    def __init__(self, llm: LLMClient, system: str | None):
        self.log = ConversationCost(llm.model, llm.log_path)
        self.last_usage: CallUsage | None = None
        params = {"system": system} if system else {}
        # A message thread keeps the conversation on the server for a few
        # minutes, so each turn sends only the new message. The helper keeps
        # the full history and replays it if the thread has expired.
        self._thread = llm._client.beta.messages.thread(
            model=llm.model,
            max_tokens=llm.max_tokens,
            unsupported_request_behavior="continue_unthreaded",
            **params,
        )

    def send(self, text: str) -> str:
        """Send one message and return the whole reply. Raises RefusedError."""
        t0 = time.perf_counter()
        reply = self._thread.send({"role": "user", "content": text})
        self.last_usage = self.log.record(reply, _ms_since(t0), mode="chat")
        if reply.stop_reason == "refusal":
            raise RefusedError("The model declined to answer.", reply)
        return _text_of(reply)

    def stream(self, text: str) -> Iterator[str]:
        """Send one message and yield the reply's text as it arrives.

        The call is logged once the stream ends, because usage only arrives at
        the end. If you stop iterating early, the stream is closed and that call
        is not logged. Raises RefusedError after the stream if the model declined.
        """
        t0 = time.perf_counter()
        ttft_ms: int | None = None
        with self._thread.stream({"role": "user", "content": text}) as stream:
            for chunk in stream.text_stream:
                if ttft_ms is None:
                    ttft_ms = _ms_since(t0)
                yield chunk
            reply = stream.get_final_message()
        self.last_usage = self.log.record(
            reply, _ms_since(t0), mode="chat_stream", ttft_ms=ttft_ms
        )
        if reply.stop_reason == "refusal":
            raise RefusedError("The model declined to answer.", reply)

    def summary(self) -> str:
        return self.log.summary()
