from __future__ import annotations

from unittest.mock import patch

import pytest

from spinwright.llm.factory import (
    AmbiguousModelSpecError,
    MissingAPIKeyError,
    make_provider,
    parse_spec,
)


# ---------------------------------------------------------------------------
# parse_spec
# ---------------------------------------------------------------------------


def test_explicit_anthropic_prefix():
    r = parse_spec("anthropic/claude-opus-4-7")
    assert r.provider_name == "anthropic"
    assert r.model_id == "claude-opus-4-7"


def test_explicit_openai_prefix():
    r = parse_spec("openai/gpt-4o")
    assert r.provider_name == "openai"
    assert r.model_id == "gpt-4o"


def test_explicit_ollama_prefix_preserves_tag():
    """Ollama model ids commonly contain a `:<tag>` suffix (e.g. llama3.1:8b).
    The factory splits on the first ``/`` only so the tag survives intact."""
    r = parse_spec("ollama/llama3.1:8b")
    assert r.provider_name == "ollama"
    assert r.model_id == "llama3.1:8b"


def test_heuristic_anthropic_claude():
    r = parse_spec("claude-opus-4-7")
    assert r.provider_name == "anthropic"
    assert r.model_id == "claude-opus-4-7"


def test_heuristic_openai_gpt():
    r = parse_spec("gpt-4o")
    assert r.provider_name == "openai"


def test_heuristic_openai_oN_family():
    assert parse_spec("o1-mini").provider_name == "openai"
    assert parse_spec("o3-mini").provider_name == "openai"
    assert parse_spec("o4-mini").provider_name == "openai"
    assert parse_spec("o1").provider_name == "openai"


def test_bare_unknown_name_is_ambiguous():
    with pytest.raises(AmbiguousModelSpecError, match="ambiguous"):
        parse_spec("llama3.1")


def test_empty_spec_rejected():
    with pytest.raises(AmbiguousModelSpecError, match="empty"):
        parse_spec("")
    with pytest.raises(AmbiguousModelSpecError, match="empty"):
        parse_spec("   ")


def test_provider_prefix_without_model_rejected():
    with pytest.raises(AmbiguousModelSpecError, match="no model id"):
        parse_spec("anthropic/")


def test_unknown_provider_prefix_falls_through_to_heuristic():
    # `foo/whatever` is not a known provider prefix, so we treat the whole
    # thing as a bare name and try heuristics — they don't match, so error.
    with pytest.raises(AmbiguousModelSpecError):
        parse_spec("foo/whatever")


# ---------------------------------------------------------------------------
# make_provider — anthropic happy + key-resolution paths
# ---------------------------------------------------------------------------


def test_make_anthropic_uses_explicit_key():
    with patch("spinwright.llm.providers.anthropic.Anthropic"):
        provider, model_id = make_provider("claude-opus-4-7", api_key="sk-explicit")
    assert provider.name == "anthropic"
    assert model_id == "claude-opus-4-7"


def test_make_anthropic_reads_env_var(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("spinwright.llm.providers.anthropic.Anthropic"):
        provider, _ = make_provider("anthropic/claude-opus-4-7")
    assert provider.name == "anthropic"


def test_make_anthropic_missing_key_errors_clearly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        make_provider("claude-opus-4-7")


# ---------------------------------------------------------------------------
# make_provider — openai key resolution
# ---------------------------------------------------------------------------


def test_make_openai_missing_key_errors_clearly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        make_provider("openai/gpt-4o")


# ---------------------------------------------------------------------------
# make_provider — ollama needs no key
# ---------------------------------------------------------------------------


def test_make_ollama_cloud_default_requires_key(monkeypatch):
    """Ollama Cloud is the default endpoint and needs OLLAMA_API_KEY. Missing
    it gives the user a clear, actionable error — the alternative is a 401
    several seconds into the first API call."""
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    with pytest.raises(MissingAPIKeyError, match="OLLAMA_API_KEY"):
        make_provider("ollama/llama3.1:8b")


def test_make_ollama_self_hosted_no_key_needed(monkeypatch):
    """When OLLAMA_HOST overrides the cloud default, the factory treats it as
    "user picked an endpoint that doesn't need auth" and skips the key check."""
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    provider, model_id = make_provider("ollama/llama3.1:8b")
    assert provider.name == "ollama"
    assert model_id == "llama3.1:8b"


def test_make_ollama_cloud_with_key(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-cloud-token")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    provider, model_id = make_provider("ollama/llama3.1:8b")
    assert provider.name == "ollama"
    assert model_id == "llama3.1:8b"


def test_make_ollama_explicit_key_argument_overrides_env(monkeypatch):
    """Explicit ``api_key=`` short-circuits the env-var check entirely."""
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    provider, _ = make_provider("ollama/llama3.1:8b", api_key="explicit-key")
    assert provider.name == "ollama"


# ---------------------------------------------------------------------------
# openrouter
# ---------------------------------------------------------------------------


def test_explicit_openrouter_prefix_keeps_org_slash():
    """OpenRouter ids are themselves ``org/model``; only the first ``/`` is
    the provider separator."""
    r = parse_spec("openrouter/anthropic/claude-sonnet-4.6")
    assert r.provider_name == "openrouter"
    assert r.model_id == "anthropic/claude-sonnet-4.6"


def test_openrouter_latest_alias_passes_through():
    r = parse_spec("openrouter/~anthropic/claude-sonnet-latest")
    assert r.model_id == "~anthropic/claude-sonnet-latest"


def test_make_openrouter_missing_key_errors_clearly(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    # An OpenAI key must not be used as a fallback; OpenRouter rejects it.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        make_provider("openrouter/openai/gpt-5.2")


def test_make_openrouter_reads_env_var(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    provider, model_id = make_provider("openrouter/openai/gpt-5.2")
    assert provider.name == "openrouter"
    assert model_id == "openai/gpt-5.2"
