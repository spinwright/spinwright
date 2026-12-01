from __future__ import annotations

from unittest.mock import patch

from spinwright.llm.providers.openrouter import (
    OPENROUTER_BASE_URL,
    OpenRouterProvider,
)


def test_constructor_targets_openrouter_with_explicit_key():
    with patch("spinwright.llm.providers.openai.OpenAI") as mock_sdk:
        p = OpenRouterProvider(api_key="sk-or-v1-test")
    kwargs = mock_sdk.call_args.kwargs
    assert kwargs["base_url"] == OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"
    assert kwargs["api_key"] == "sk-or-v1-test"
    assert p.name == "openrouter"


def test_constructor_sends_app_attribution_headers():
    with patch("spinwright.llm.providers.openai.OpenAI") as mock_sdk:
        OpenRouterProvider(api_key="k")
    headers = mock_sdk.call_args.kwargs["default_headers"]
    assert headers["X-OpenRouter-Title"] == "spinwright"
    assert headers["HTTP-Referer"].startswith("https://")


def test_model_id_passed_through_to_chat_completions():
    with patch("spinwright.llm.providers.openai.OpenAI") as mock_sdk:
        p = OpenRouterProvider(api_key="k")
    create = mock_sdk.return_value.chat.completions.create
    create.return_value = None  # unmarshal not under test
    with patch("spinwright.llm.providers.openai._unmarshal_response"):
        p.create_message(
            model="anthropic/claude-sonnet-4.6",
            system="sys",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            max_tokens=10,
            cache_static_prefix=False,
        )
    assert create.call_args.kwargs["model"] == "anthropic/claude-sonnet-4.6"
