from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from spinwright.llm.providers.base import Provider


# ----------------------------------------------------------------------------
# Public types
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolDefinition:
    """One tool exposed to the LLM. Based on custom tool definitions in Anthropic's Messages API.

    ``input_schema`` is a JSON schema describing the tool's input arguments.
    ``handler`` receives the parsed input dict and returns any JSON-serializable
    value (or raises — exceptions are reported back to the model as is_error).
    """

    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], Any]


@dataclass(frozen=True)
class TurnRecord:
    """One turn in the conversation, captured for logging and replay.

    For assistant turns: ``stop_reason`` and ``usage`` are populated.
    For user turns (initial message and tool results): both are None.
    """

    role: str  # "user" | "assistant"
    content: list[dict]
    stop_reason: str | None = None
    usage: dict | None = None


@dataclass
class ConversationResult:
    stop_reason: str
    turns: list[TurnRecord]
    final_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    tool_calls: list[dict] = field(default_factory=list)


class DispatchError(RuntimeError):
    pass


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------


def run_conversation(
    provider: Provider,
    *,
    model: str,
    system: str,
    initial_user_message: str | list[dict],
    tools: list[ToolDefinition],
    max_turns: int = 30,
    max_tokens: int = 8192,
    max_tokens_ceiling: int = 32768,
    cache_static_prefix: bool = True,
    on_progress: Callable[[str], None] | None = None,
    deadline: float | None = None,
    wrap_up_note: str = "",
    wrap_up_turns: int = 0,
    wrap_up_seconds: float = 0,
    require_tool: str | None = None,
    tool_result_note: Callable[[], str | None] | None = None,
) -> ConversationResult:
    """Drive a tool-use conversation to completion.

    Loops until the model emits ``stop_reason == "end_turn"``, ``max_turns`` is
    reached, ``deadline`` (a ``time.monotonic()`` value) has passed before a
    request (``stop_reason = "deadline"``), or an unrecoverable stop reason
    fires.

    ``wrap_up_note``, if given, is appended once to the tool results when the
    end is near: at most ``wrap_up_turns`` requests left, or at most
    ``wrap_up_seconds`` before ``deadline``. It tells the model to finish
    (e.g. submit its verdict) instead of reading more.

    ``require_tool``: if the model ends its turn without ever calling this
    tool, it is asked once more to call it.

    ``tool_result_note``: called after each round of tool calls; a returned
    string is appended (as an orchestrator note) to the last tool result.
    The caller decides when and how often to return one.

    Tool calls in the model's response are dispatched through their
    ``handler`` and the results are fed back as a user message. A reply cut
    off at ``max_tokens`` is retried with a doubled cap (then once more at
    the ceiling with a brevity note); retries don't count against
    ``max_turns``.

    ``provider`` is a ``spinwright.llm.providers.base.Provider`` instance —
    obtain one via ``spinwright.llm.factory.make_provider(model_spec)``. All
    providers normalize their response to Anthropic-style content blocks, so
    this loop is provider-agnostic.

    Caching: Anthropic's cache prefix order is ``tools → system → messages``.
    A single ``cache_control`` marker on the last system block therefore caches
    both tools and system in one breakpoint — that's what ``cache_static_prefix``
    does. We don't add a separate marker on tools because it would create a
    redundant second breakpoint without changing what gets cached. Non-Anthropic
    providers silently strip the marker (OpenAI auto-caches; Ollama has no
    caching).

    ``on_progress``, if given, is called with a short human-readable string
    after each model turn — used by the CLI to stream agent activity (turn
    number, stop reason, tool calls, token usage) so a long-running conversation
    isn't a silent black box in CI logs. It must not raise.
    """
    emit = on_progress or _noop_progress
    handlers = {t.name: t.handler for t in tools}
    system_payload = _build_system(system, cache=cache_static_prefix)
    tools_payload = _build_tools(tools)

    initial_content = (
        [{"type": "text", "text": initial_user_message}]
        if isinstance(initial_user_message, str)
        else initial_user_message
    )
    messages: list[dict] = [{"role": "user", "content": initial_content}]
    turns: list[TurnRecord] = [TurnRecord(role="user", content=initial_content)]
    tool_calls: list[dict] = []

    result = ConversationResult(stop_reason="unknown", turns=turns, final_text="")
    # Output cap for the next request. Reasoning models spend hidden thinking
    # tokens inside it, so a reply can hit the cap with nothing visible; such
    # a turn is retried with a doubled cap (up to ``max_tokens_ceiling``)
    # instead of ending the conversation.
    cap = max_tokens
    ceiling_nudged = False
    required_nudged = False
    wrapped_up = False

    # ``turn_no`` counts model turns; a retry of a truncated reply re-asks
    # the same turn and doesn't use one up (a review given 12 turns once lost
    # its last two to retries and never submitted). Retries per turn are
    # bounded: the cap doubles to the ceiling, then one nudged retry.
    turn_no = 0
    while True:
        if turn_no >= max_turns:
            result.stop_reason = "max_turns"
            break
        turn_no += 1
        if deadline is not None and time.monotonic() >= deadline:
            result.stop_reason = "deadline"
            emit("time limit reached; ending the conversation")
            break
        response = provider.create_message(
            model=model,
            system=system_payload,
            messages=messages,
            tools=tools_payload,
            max_tokens=cap,
            cache_static_prefix=cache_static_prefix,
        )
        assistant_content = response.content
        messages.append({"role": "assistant", "content": assistant_content})
        usage_dict = response.usage
        turns.append(
            TurnRecord(
                role="assistant",
                content=assistant_content,
                stop_reason=response.stop_reason,
                usage=usage_dict,
            )
        )
        _accumulate_usage(result, usage_dict)
        result.final_text = _extract_text(assistant_content)
        result.stop_reason = response.stop_reason or "unknown"
        emit(
            _turn_progress(
                turn_no, max_turns, response.stop_reason, assistant_content, usage_dict
            )
        )

        if response.stop_reason == "end_turn":
            if (
                require_tool
                and not required_nudged
                and not any(c["name"] == require_tool for c in tool_calls)
            ):
                # Ended without the tool whose call is the conversation's
                # result (e.g. submit_review): ask once more.
                required_nudged = True
                note = [
                    {
                        "type": "text",
                        "text": f"[orchestrator] You ended your turn without "
                        f"calling `{require_tool}`. Call it now.",
                    }
                ]
                messages.append({"role": "user", "content": note})
                turns.append(TurnRecord(role="user", content=note))
                emit(f"ended without {require_tool}; asking once more")
                continue
            break

        if response.stop_reason == "max_tokens" and cap < max_tokens_ceiling:
            # A truncated reply can't be replayed (it may hold a half-written
            # tool call), so drop it and re-ask with more room. Its tokens are
            # still counted and its turn still recorded.
            messages.pop()
            cap = min(cap * 2, max_tokens_ceiling)
            emit(f"output hit the token cap; retrying the turn with max_tokens={cap}")
            turn_no -= 1
            continue

        if response.stop_reason == "max_tokens" and not ceiling_nudged:
            # Truncated even at the ceiling (seen live: glm-5.4 reasoning past
            # 32k tokens). Re-ask once at the ceiling with a note to keep the
            # reasoning short; a second truncation ends the conversation.
            messages.pop()
            ceiling_nudged = True
            _append_note(messages[-1], _CEILING_NOTE.format(cap=cap))
            emit("output hit the token ceiling; retrying once with a brevity note")
            turn_no -= 1
            continue

        if response.stop_reason != "tool_use":
            # max_tokens, refusal, pause_turn, etc. — surface and exit.
            break

        tool_results = []
        for block in assistant_content:
            if block.get("type") != "tool_use":
                continue
            call_record = {
                "id": block["id"],
                "name": block["name"],
                "input": block.get("input", {}),
            }
            tool_calls.append(call_record)
            tool_results.append(_dispatch_tool(block, handlers))

        if not tool_results:
            # stop_reason said tool_use but we found none — broken response.
            raise DispatchError(
                "stop_reason=tool_use but no tool_use blocks in content"
            )

        if tool_result_note is not None:
            extra = tool_result_note()
            if extra:
                _append_note({"content": tool_results}, extra)
                emit("orchestrator note sent")

        if wrap_up_note and not wrapped_up:
            near_turns = wrap_up_turns > 0 and max_turns - turn_no <= wrap_up_turns
            near_time = (
                deadline is not None
                and wrap_up_seconds > 0
                and deadline - time.monotonic() <= wrap_up_seconds
            )
            if near_turns or near_time:
                # Inside the last tool result (a string), so providers that
                # map tool results to role:tool messages keep it.
                _append_note({"content": tool_results}, wrap_up_note)
                wrapped_up = True
                emit("wrap-up note sent")

        user_content = tool_results
        messages.append({"role": "user", "content": user_content})
        turns.append(TurnRecord(role="user", content=user_content))

    result.tool_calls = tool_calls
    return result


# ----------------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------------


_CEILING_NOTE = (
    "Your previous reply used its whole output budget ({cap:,} tokens) "
    "without finishing. Keep your reasoning short this time: reply directly "
    "with the next tool call or your final answer."
)


def _append_note(message: dict, note: str) -> None:
    """Append an orchestrator note to the last block of a user message: a
    tool result's string content or a text block. Inside the block rather
    than as a new one, so providers that map tool results to role:tool
    messages keep it."""
    text = f"\n\n[orchestrator] {note}"
    content = message["content"]
    if isinstance(content, str):
        message["content"] = content + text
        return
    last = content[-1]
    if last.get("type") == "tool_result" and isinstance(last.get("content"), str):
        last["content"] += text
    elif last.get("type") == "text":
        last["text"] += text
    else:
        content.append({"type": "text", "text": text.lstrip()})


def _noop_progress(_msg: str) -> None:
    pass


def _turn_progress(
    turn_no: int,
    max_turns: int,
    stop_reason: str | None,
    content: list[dict],
    usage: dict,
) -> str:
    """One-line summary of an agent turn for progress streaming."""
    tool_names = [b.get("name", "?") for b in content if b.get("type") == "tool_use"]
    parts = [f"turn {turn_no}/{max_turns}: {stop_reason or 'unknown'}"]
    if tool_names:
        parts.append("→ " + ", ".join(tool_names))
    tin = usage.get("input_tokens", 0) or 0
    tout = usage.get("output_tokens", 0) or 0
    parts.append(f"(in={tin} out={tout})")
    return " ".join(parts)


def _build_system(system: str, *, cache: bool) -> list[dict]:
    block: dict = {"type": "text", "text": system}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


def _build_tools(tools: list[ToolDefinition]) -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in tools
    ]


def _accumulate_usage(result: ConversationResult, usage: dict) -> None:
    result.input_tokens += usage.get("input_tokens", 0) or 0
    result.output_tokens += usage.get("output_tokens", 0) or 0
    result.cache_creation_input_tokens += (
        usage.get("cache_creation_input_tokens", 0) or 0
    )
    result.cache_read_input_tokens += usage.get("cache_read_input_tokens", 0) or 0


def _extract_text(content: list[dict]) -> str:
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


def _dispatch_tool(block: dict, handlers: dict[str, Callable[[dict], Any]]) -> dict:
    name = block.get("name", "")
    tool_use_id = block.get("id", "")
    tool_input = block.get("input", {}) or {}
    handler = handlers.get(name)
    if handler is None:
        return _tool_error(tool_use_id, f"unknown tool {name!r}")
    try:
        output = handler(tool_input)
    except Exception:
        return _tool_error(tool_use_id, traceback.format_exc())
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": _serialize_tool_output(output),
    }


def _tool_error(tool_use_id: str, message: str) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": message,
        "is_error": True,
    }


def _serialize_tool_output(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, default=str, indent=2)
    except (TypeError, ValueError):
        return repr(output)
