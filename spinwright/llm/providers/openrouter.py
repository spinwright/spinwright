"""OpenRouter via its OpenAI-compatible Chat Completions endpoint.

OpenRouter (https://openrouter.ai) fronts many upstream providers behind one
API key. Its ``/api/v1/chat/completions`` endpoint uses the OpenAI wire
format, including ``tools`` / ``tool_calls`` (tool support varies by model;
see https://openrouter.ai/models?supported_parameters=tools), so we reuse
``OpenAIProvider`` and only change the base URL and headers.

Model ids are OpenRouter's own ``<org>/<model>`` ids, passed through
unchanged: the spec ``openrouter/anthropic/claude-sonnet-4.6`` sends model
``anthropic/claude-sonnet-4.6``.

Env vars:
    OPENROUTER_API_KEY  Bearer token (``sk-or-v1-…``). Required. Passed
                        explicitly so the openai SDK never falls back to
                        OPENAI_API_KEY, which OpenRouter rejects.
"""

from __future__ import annotations

from spinwright.llm.providers.openai import OpenAIProvider

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Optional OpenRouter app-attribution headers. They identify the client app
# (spinwright), not the user.
_ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://github.com/spinwright/spinwright",
    "X-OpenRouter-Title": "spinwright",
}


class OpenRouterProvider(OpenAIProvider):
    """OpenRouter via the openai-compat endpoint at ``OPENROUTER_BASE_URL``."""

    name = "openrouter"
    max_tokens_param = "max_tokens"  # OpenRouter's documented field

    def __init__(self, api_key: str) -> None:
        super().__init__(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            default_headers=_ATTRIBUTION_HEADERS,
        )
