"""Log tokens, latency and cost for every LLM call.

Each call is appended as one JSON line to a log file (llm_calls.jsonl by default),
tagged with a conversation id and a mode (chat, chat_stream, extract, ...). Token
counts come from the `usage` object the API returns, never from our own estimates.

In code:
    tracker = ConversationCost(model="claude-haiku-5-5")
    usage = tracker.record(reply, latency_ms=850, mode="chat")
    print(usage.line())
    print(tracker.summary())

From the terminal (report by conversation and by mode):
    uv run python cost_logger.py
"""

from __future__ import annotations

import json
import sys
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LOG = Path("llm_calls.jsonl")
MTOK = 1_000_000

# USD per million tokens: (input, output). Prices from the Anthropic pricing page.
# Leave a model out rather than guess: its calls are logged with cost None.
PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Claude Haiku 5.5 charges more once a prompt passes 100K tokens.
LONG_CONTEXT: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}
# Cache reads, as a multiple of the input price.
CACHE_READ_MULT: dict[str, float] = {
    "claude-fable-5-2": 0.025,
    "claude-opus-5-5": 0.05,
    "claude-sonnet-5-5": 0.05,
    "claude-haiku-5-5": 0.10,
}
CACHE_WRITE_MULT = 1.25  # 5-minute cache writes


@dataclass
class CallUsage:
    """Tokens, latency and cost of one API call."""

    conversation_id: str
    turn: int
    model: str
    input_tokens: int  # uncached input
    cache_write_tokens: int
    cache_read_tokens: int
    output_tokens: int
    latency_ms: int
    input_cost: float | None
    output_cost: float | None
    ts: str = ""
    # Fields below have defaults so log lines written before they existed still load.
    mode: str = "chat"  # which kind of request: chat, chat_stream, extract, ...
    ttft_ms: int | None = None  # time to first token; streamed calls only

    @property
    def total_input_tokens(self) -> int:
        """Every prompt token billed on this call: uncached, cache writes and cache reads."""
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    @property
    def cost(self) -> float | None:
        if self.input_cost is None or self.output_cost is None:
            return None
        return self.input_cost + self.output_cost

    def line(self) -> str:
        cost = "n/a" if self.cost is None else f"${self.cost:.6f}"
        ttft = "" if self.ttft_ms is None else f" (first token {self.ttft_ms:,} ms)"
        return (
            f"[{self.mode} #{self.turn}] in {self.total_input_tokens:,} tok · "
            f"out {self.output_tokens:,} tok · {self.latency_ms:,} ms{ttft} · {cost}"
        )


def price_call(
    model: str, input_tokens: int, cache_write: int, cache_read: int, output_tokens: int
) -> tuple[float | None, float | None]:
    """Return (input_cost, output_cost) in USD, or (None, None) for a model with no price."""
    if model not in PRICES:
        return None, None
    in_price, out_price = PRICES[model]
    prompt_tokens = input_tokens + cache_write + cache_read
    if model in LONG_CONTEXT and prompt_tokens > LONG_CONTEXT[model][0]:
        _, in_price, out_price = LONG_CONTEXT[model]
    input_cost = (
        input_tokens * in_price
        + cache_write * in_price * CACHE_WRITE_MULT
        + cache_read * in_price * CACHE_READ_MULT.get(model, 1.0)
    ) / MTOK
    output_cost = output_tokens * out_price / MTOK
    return input_cost, output_cost


class ConversationCost:
    """Records every call in one conversation and keeps running totals."""

    def __init__(self, model: str, log_path: str | Path = DEFAULT_LOG):
        self.model = model
        self.log_path = Path(log_path)
        self.conversation_id = uuid.uuid4().hex[:12]
        self.calls: list[CallUsage] = []

    def record(
        self, reply, latency_ms: int, *, mode: str = "chat", ttft_ms: int | None = None
    ) -> CallUsage:
        """Log one API reply (a Message or BetaMessage) and return its usage."""
        u = reply.usage
        model = reply.model or self.model
        inp = u.input_tokens
        cw = u.cache_creation_input_tokens or 0  # Optional: None when no cache write
        cr = u.cache_read_input_tokens or 0  # Optional: None when no cache read
        out = u.output_tokens
        input_cost, output_cost = price_call(model, inp, cw, cr, out)
        call = CallUsage(
            conversation_id=self.conversation_id,
            turn=len(self.calls) + 1,
            model=model,
            input_tokens=inp,
            cache_write_tokens=cw,
            cache_read_tokens=cr,
            output_tokens=out,
            latency_ms=latency_ms,
            input_cost=input_cost,
            output_cost=output_cost,
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
            mode=mode,
            ttft_ms=ttft_ms,
        )
        self.calls.append(call)
        try:
            with self.log_path.open("a") as f:
                f.write(json.dumps(asdict(call)) + "\n")
        except OSError as e:  # logging must never break the chat
            print(
                f"(cost_logger: could not write {self.log_path}: {e})", file=sys.stderr
            )
        return call

    def summary(self) -> str:
        return format_totals(f"Conversation {self.conversation_id}", self.calls)


def format_totals(title: str, calls: list[CallUsage]) -> str:
    in_tok = sum(c.total_input_tokens for c in calls)
    out_tok = sum(c.output_tokens for c in calls)
    unpriced = any(c.cost is None for c in calls)
    in_cost = sum(c.input_cost or 0 for c in calls)
    out_cost = sum(c.output_cost or 0 for c in calls)
    latency = sum(c.latency_ms for c in calls)
    note = "  (some calls unpriced)" if unpriced else ""
    return (
        f"{title}: {len(calls)} calls, {latency / 1000:.1f} s total\n"
        f"  input : {in_tok:>10,} tokens  ${in_cost:.6f}\n"
        f"  output: {out_tok:>10,} tokens  ${out_cost:.6f}\n"
        f"  total : {in_tok + out_tok:>10,} tokens  ${in_cost + out_cost:.6f}{note}"
    )


def load_calls(log_path: str | Path = DEFAULT_LOG) -> list[CallUsage]:
    path = Path(log_path)
    if not path.exists():
        return []
    calls = []
    for line in path.read_text().splitlines():
        if line.strip():
            calls.append(CallUsage(**json.loads(line)))
    return calls


def report(log_path: str | Path = DEFAULT_LOG) -> str:
    """Per-conversation totals, per-mode totals, then a grand total, from the log file."""
    calls = load_calls(log_path)
    if not calls:
        return f"No calls logged in {log_path}."
    by_conv: dict[str, list[CallUsage]] = defaultdict(list)
    by_mode: dict[str, list[CallUsage]] = defaultdict(list)
    for c in calls:
        by_conv[c.conversation_id].append(c)
        by_mode[c.mode].append(c)
    parts = [
        format_totals(f"Conversation {cid} [{cs[0].mode}] (started {cs[0].ts})", cs)
        for cid, cs in by_conv.items()
    ]
    parts += [format_totals(f"MODE {mode}", cs) for mode, cs in sorted(by_mode.items())]
    parts.append(format_totals(f"ALL {len(by_conv)} conversations", calls))
    return "\n\n".join(parts)


if __name__ == "__main__":
    print(report(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOG))
