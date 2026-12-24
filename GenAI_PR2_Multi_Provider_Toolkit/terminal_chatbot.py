"""
terminal_chatbot.py
Task 2 Deliverable: Simple terminal multi-turn chatbot demonstrating:
1. System / user / assistant message history
2. Sliding-window trimming to the last N turns
3. Live streaming output
4. Provider switching (gemini / groq / openai)

Run with: python terminal_chatbot.py
Author: Krish Desai (GRID: 10061)
"""

from llm_client import chat, get_provider_model


def trim_history(messages, max_turns=4):
    """Keep the system message plus only the last max_turns user+assistant pairs."""
    if not messages:
        return []
    system_msgs = [m for m in messages if m["role"] == "system"]
    convo_msgs = [m for m in messages if m["role"] != "system"]
    trimmed = convo_msgs[-(max_turns * 2):]
    return system_msgs + trimmed


def main():
    print("=== PR 2 Terminal Chatbot (Stateless Multi-Turn Demo) ===")
    provider = input("Choose provider [gemini / groq / openai] (default: gemini): ").strip().lower() or "gemini"
    max_turns = 4
    print(f"Using {provider} ({get_provider_model(provider)}) | Keeping last {max_turns} turns.")
    print("Type 'quit' to exit.\n")

    history = [
        {"role": "system", "content": "You are a concise, helpful study buddy. Keep replies under 3 sentences."}
    ]

    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            print("Bye!")
            break

        history.append({"role": "user", "content": user_text})
        history = trim_history(history, max_turns=max_turns)

        print(f"AI ({provider}): ", end="", flush=True)
        chunks = []
        for chunk in chat(provider, history, stream=True, temperature=0.4, task="terminal_chat"):
            print(chunk, end="", flush=True)
            chunks.append(chunk)
        print("\n")

        history.append({"role": "assistant", "content": "".join(chunks)})
        print(f"[History messages sent next turn: {len(history)}]\n")


if __name__ == "__main__":
    main()
