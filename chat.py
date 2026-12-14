import time

from anthropic import Anthropic

from cost_logger import ConversationCost

MODEL = "claude-haiku-5-5"


def main():
    # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
    client = Anthropic()
    # One tracker per conversation; every call is appended to llm_calls.jsonl.
    tracker = ConversationCost(model=MODEL)

    # A message thread keeps the conversation on the server for a few minutes,
    # so each turn sends only the new message instead of the whole history.
    # Creating the helper sends no request; the first send() creates the thread.
    thread = client.beta.messages.thread(
        model=MODEL,
        max_tokens=1024,
        system="You are a helpful assistant. Keep replies short.",
        # If the API refuses threads for this account, carry on without one
        # (the helper then sends the full history each turn).
        unsupported_request_behavior="continue_unthreaded",
    )

    print("Chat with Claude. Type 'quit' or press Ctrl+D to exit.\n")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.lower() in {"quit", "exit"}:
            break
        if not user_text:
            continue

        # The helper keeps the full conversation in memory, continues the
        # thread on later turns, and replays the history if the thread expired.
        t0 = time.perf_counter()
        reply = thread.send({"role": "user", "content": user_text})
        latency_ms = int((time.perf_counter() - t0) * 1000)

        # A refused call is still billed, so log it before anything else.
        usage = tracker.record(reply, latency_ms)

        if reply.stop_reason == "refusal":
            print("Claude: (declined to answer; try rephrasing)\n")
            continue

        text = "".join(block.text for block in reply.content if block.type == "text")
        print(f"Claude: {text}")
        print(f"  {usage.line()}\n")

    if tracker.calls:
        print(tracker.summary())


if __name__ == "__main__":
    main()
