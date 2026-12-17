"""Terminal chat with Claude, streamed by default.

uv run python chat.py              # streamed replies (mode: chat_stream)
uv run python chat.py --no-stream  # whole replies at once (mode: chat)
"""

import argparse

from dotenv import load_dotenv

from llm_client import LLMClient, RefusedError


def main():
    parser = argparse.ArgumentParser(description="Chat with Claude")
    parser.add_argument(
        "--no-stream", action="store_true", help="wait for whole replies"
    )
    args = parser.parse_args()

    load_dotenv()  # copies .env into the environment before the client is created
    llm = LLMClient()
    chat = llm.start_chat(system="You are a helpful assistant. Keep replies short.")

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

        print("Claude: ", end="", flush=True)
        try:
            if args.no_stream:
                print(chat.send(user_text))
            else:
                for chunk in chat.stream(user_text):
                    print(chunk, end="", flush=True)
                print()
        except RefusedError:
            print("(declined to answer; try rephrasing)")
        if chat.last_usage:
            print(f"  {chat.last_usage.line()}\n")

    if chat.log.calls:
        print(chat.summary())


if __name__ == "__main__":
    main()
