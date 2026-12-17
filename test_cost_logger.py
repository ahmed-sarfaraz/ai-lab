from types import SimpleNamespace

import pytest

from cost_logger import ConversationCost, load_calls, price_call, report


def fake_reply(model="claude-haiku-5-5", inp=0, out=0, cache_write=0, cache_read=0):
    usage = SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )
    return SimpleNamespace(model=model, usage=usage)


def test_haiku_basic_price():
    # Under the 100K long-context threshold: $0.10 input, $0.50 output per MTok
    assert price_call("claude-haiku-5-5", 50_000, 0, 0, 10_000) == pytest.approx(
        (0.005, 0.005)
    )


def test_cache_write_and_read_multipliers():
    # Opus 5.5: input $4, write 1.25x = $5, read 0.05x = $0.20 per MTok
    input_cost, _ = price_call("claude-opus-5-5", 0, 1_000_000, 1_000_000, 0)
    assert input_cost == pytest.approx(5.00 + 0.20)


def test_haiku_long_context_tier():
    # Prompt over 100K tokens: $0.50 input, $2.50 output per MTok
    input_cost, output_cost = price_call("claude-haiku-5-5", 200_000, 0, 0, 1_000)
    assert input_cost == pytest.approx(0.10)
    assert output_cost == pytest.approx(0.0025)


def test_unknown_model_is_unpriced():
    assert price_call("some-new-model", 10, 0, 0, 10) == (None, None)


def test_conversation_totals_and_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    tracker = ConversationCost(model="claude-haiku-5-5", log_path=log)
    tracker.record(fake_reply(inp=1_000, out=200), latency_ms=500)
    tracker.record(fake_reply(inp=1_300, out=100), latency_ms=700)

    assert [c.turn for c in tracker.calls] == [1, 2]
    summary = tracker.summary()
    assert "2,300 tokens" in summary  # input total
    assert "300 tokens" in summary  # output total

    logged = load_calls(log)
    assert len(logged) == 2
    assert {c.conversation_id for c in logged} == {tracker.conversation_id}
    assert "ALL 1 conversations" in report(log)


def test_mode_and_ttft_are_logged_and_reported(tmp_path):
    log = tmp_path / "calls.jsonl"
    chat = ConversationCost(model="claude-haiku-5-5", log_path=log)
    chat.record(
        fake_reply(inp=100, out=10), latency_ms=900, mode="chat_stream", ttft_ms=200
    )
    extract = ConversationCost(model="claude-haiku-5-5", log_path=log)
    extract.record(fake_reply(inp=50, out=5), latency_ms=400, mode="extract")

    logged = load_calls(log)
    assert [c.mode for c in logged] == ["chat_stream", "extract"]
    assert logged[0].ttft_ms == 200
    assert "first token 200 ms" in logged[0].line()
    text = report(log)
    assert "MODE chat_stream" in text and "MODE extract" in text


def test_old_log_lines_without_mode_still_load(tmp_path):
    log = tmp_path / "old.jsonl"
    log.write_text(
        '{"conversation_id": "abc", "turn": 1, "model": "claude-haiku-5-5", '
        '"input_tokens": 10, "cache_write_tokens": 0, "cache_read_tokens": 0, '
        '"output_tokens": 5, "latency_ms": 100, "input_cost": 0.0, '
        '"output_cost": 0.0, "ts": "2026-12-14T00:00:00+00:00"}\n'
    )
    [call] = load_calls(log)
    assert call.mode == "chat" and call.ttft_ms is None
