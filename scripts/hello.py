"""Phase 0 smoke test: one Claude API call. Run: uv run python scripts/hello.py"""

import anthropic

from netagent.config import request_kwargs


def main() -> None:
    # Credentials come from ANTHROPIC_API_KEY (.env) or `ant auth login`.
    client = anthropic.Anthropic()

    # beta.messages because the refusal fallback in request_kwargs is a beta feature.
    response = client.beta.messages.create(
        **request_kwargs(effort="low"),
        max_tokens=2000,  # cap on generated tokens (thinking + text)
        messages=[  # full history is sent each call; the API is stateless
            {"role": "user", "content": "In one sentence: what is a biological network resource?"}
        ],
    )

    # Always check why the model stopped before using the content.
    if response.stop_reason == "refusal":
        print("Refused:", response.stop_details)
        return

    # content is a list of blocks (thinking, text, tool_use...); keep the text ones.
    text = "".join(b.text for b in response.content if b.type == "text")
    print(text)
    print(f"\n{response.model} | {response.usage.input_tokens} in / "
          f"{response.usage.output_tokens} out tokens")


if __name__ == "__main__":
    try:
        main()
    except anthropic.AuthenticationError:
        print("Not authenticated: run `ant auth login`, or put ANTHROPIC_API_KEY in .env")
