"""Preflight: one tiny tool-calling round trip per model before a matrix
runs, through the same provider code the loop uses. Catches wrong model
slugs, missing keys, models without tool calling and response-format quirks
for the price of one call per model."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from spinwright.llm import factory as factory_mod
from spinwright.llm.dispatch import ToolDefinition, run_conversation

from .cell import classify_error


@dataclass
class PreflightResult:
    model: str
    ok: bool
    detail: str
    error_kind: str | None
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


_SYSTEM = (
    "You are a connectivity check. Call the `record_answer` tool exactly once "
    "with the value of 2 + 3, then end your turn with the word done."
)


def check_model(
    spec: str,
    *,
    provider_factory: Callable | None = None,
) -> PreflightResult:
    factory = provider_factory or factory_mod.make_provider
    got: dict = {}

    def _record(args: dict) -> str:
        got.update(args)
        return "recorded"

    tool = ToolDefinition(
        name="record_answer",
        description="Record the numeric answer.",
        input_schema={
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
        },
        handler=_record,
    )
    start = time.monotonic()
    try:
        provider, model_id = factory(spec)
        conv = run_conversation(
            provider,
            model=model_id,
            system=_SYSTEM,
            initial_user_message="Run the check.",
            tools=[tool],
            max_turns=3,
            max_tokens=2048,
        )
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        return PreflightResult(
            spec, False, msg[:500], classify_error(msg), time.monotonic() - start
        )
    secs = round(time.monotonic() - start, 1)
    if "answer" not in got:
        return PreflightResult(
            spec,
            False,
            f"no tool call (stop_reason={conv.stop_reason}; "
            f"text={conv.final_text[:200]!r})",
            "no_tool_call",
            secs,
        )
    try:
        ok_value = int(got["answer"]) == 5
    except (TypeError, ValueError):
        ok_value = False
    detail = f"tool call ok in {secs}s" + (
        "" if ok_value else f" (answer={got['answer']!r})"
    )
    return PreflightResult(spec, True, detail, None, secs)


def preflight(
    models: list[str], *, provider_factory: Callable | None = None
) -> list[PreflightResult]:
    return [check_model(m, provider_factory=provider_factory) for m in models]
