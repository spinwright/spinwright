"""Shared ``--model`` / ``--supervisor-model`` / ``--worker-model`` handling
for the LLM-driven commands (extract, optimize, run)."""

from __future__ import annotations

import argparse
import sys
from typing import Callable

from spinwright.config import Config
from spinwright.llm import factory as factory_mod

RolesFactory = Callable[[str, str], factory_mod.ModelRoles]

_SPEC_HELP = (
    "A model spec is explicit `provider/model_id` — `anthropic/claude-opus-5-5`, "
    "`openai/gpt-5-mini`, `ollama/glm-5.2`, `openrouter/anthropic/claude-sonnet-4.6` "
    "(OpenRouter ids pass through after the first `/`) — or a bare name "
    "auto-routed by heuristics (`claude-*` → anthropic, `gpt-*` / `o[1-9]-*` → "
    "openai). The matching API key must be set: ANTHROPIC_API_KEY, "
    "OPENAI_API_KEY, OPENROUTER_API_KEY, or OLLAMA_API_KEY for hosted Ollama "
    "Cloud (OLLAMA_HOST points at a self-hosted endpoint, which needs no key)."
)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--supervisor-model",
        default=None,
        metavar="SPEC",
        help=(
            "Model for analysis, delegation and reviews (default: [models] "
            "supervisor, else anthropic/claude-opus-5-5). " + _SPEC_HELP
        ),
    )
    parser.add_argument(
        "--worker-model",
        default=None,
        metavar="SPEC",
        help=(
            "Model that writes code and runs tools (default: [models] worker, "
            "else anthropic/claude-haiku-5-5)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="SPEC",
        help=(
            "Use one model for both roles. --supervisor-model / --worker-model "
            "take precedence over it."
        ),
    )


def resolve_specs(args: argparse.Namespace, cfg: Config) -> tuple[str, str]:
    """Per role: specific flag > --model > config (role key > model > default)."""
    both = getattr(args, "model", None)
    sup = getattr(args, "supervisor_model", None) or both or cfg.models.supervisor_spec
    wrk = getattr(args, "worker_model", None) or both or cfg.models.worker_spec
    return sup, wrk


def build_roles(
    args: argparse.Namespace,
    cfg: Config,
    roles_factory: RolesFactory = factory_mod.make_roles,
) -> factory_mod.ModelRoles | None:
    """Resolve and construct both roles; on a missing key or bad spec, print
    the error and return None (callers exit 2)."""
    sup, wrk = resolve_specs(args, cfg)
    try:
        roles = roles_factory(sup, wrk)
    except (factory_mod.MissingAPIKeyError, factory_mod.AmbiguousModelSpecError) as e:
        print(f"error: {e}", file=sys.stderr)
        return None
    print(f"using supervisor {sup}, worker {wrk}", file=sys.stderr)
    return roles
