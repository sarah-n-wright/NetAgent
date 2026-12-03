"""Central place for model settings, so every experiment records what it ran with."""

from dotenv import load_dotenv

load_dotenv()  # loads .env (ANTHROPIC_CONFIG_DIR, or ANTHROPIC_API_KEY)

# Change this line to switch models. Options: "claude-haiku-5-5", "claude-haiku-4-5",
# "claude-sonnet-5-5", "claude-opus-5-5".
MODEL = "claude-haiku-5-5"

EFFORT = "medium"  # how hard the model thinks: low / medium / high / xhigh / max

# Server-side refusal fallback: if a safety classifier declines (bio content can
# occasionally trip one), the API re-runs the request on a fallback model.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Not every model accepts every setting; sending an unsupported one is a 400 error.
SUPPORTS_ADAPTIVE_THINKING_AND_EFFORT = {
    "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"
}
SUPPORTS_FALLBACKS = {"claude-sonnet-5-5", "claude-opus-5-5"}


def request_kwargs(effort: str = EFFORT, model: str = MODEL) -> dict:
    """Common keyword args for client.beta.messages.create(...), adjusted per model."""
    kwargs: dict = {"model": model}
    if model in SUPPORTS_ADAPTIVE_THINKING_AND_EFFORT:
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": effort}
    if model in SUPPORTS_FALLBACKS:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    return kwargs
