"""Phase 0 smoke test: one Claude API call. Run: uv run python scripts/hello.py"""

import anthropic

from netagent.config import request_kwargs


def main() -> None:
    # Credentials come from the environment (.env): an `ant auth login` or ANTHROPIC_API_KEY.
    client = anthropic.Anthropic()

    # beta.messages because the refusal fallback (Sonnet/Opus) is a beta feature.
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


LOGIN_HELP = "Run `ant auth login`, or set ANTHROPIC_API_KEY (see .env.example)."

if __name__ == "__main__":
    try:
        main()
    except anthropic.AuthenticationError:
        # Credentials were found but rejected (e.g. expired login, revoked key).
        print("Credentials rejected.", LOGIN_HELP)
    except TypeError as e:
        # No credentials found at all: the SDK raises this before sending anything.
        if "authentication method" not in str(e):
            raise
        print("No credentials found.", LOGIN_HELP)
