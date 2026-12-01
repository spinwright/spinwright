"""Scripted-conversation helpers for fake-LLM tests of the supervisor/worker
flow.

Tests queue fake model turns on one provider shared by both roles
(``ModelRoles.same(client, ...)``), so turns are consumed in call order:

    supervisor: delegate_to_worker  →  worker turns  →  supervisor end_turn
    →  (if the candidate was measured and verify passed) reviewer turns

The objects here duck-type the fake messages each test module defines (a
``content`` list of blocks with ``model_dump()``, ``stop_reason``, ``usage``),
so they can be queued alongside them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Block:
    data: dict

    def model_dump(self, *, exclude_none: bool = True) -> dict:
        return dict(self.data)


@dataclass
class _Msg:
    content: list[Any]
    stop_reason: str
    usage: dict = field(default_factory=dict)


def text_turn(text: str) -> _Msg:
    return _Msg(
        content=[_Block({"type": "text", "text": text})], stop_reason="end_turn"
    )


def tool_turn(name: str, tool_input: dict, tool_id: str) -> _Msg:
    return _Msg(
        content=[
            _Block(
                {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}
            )
        ],
        stop_reason="tool_use",
    )


def review_turns(verdict: str = "recommend", summary: str = "Worth it.") -> list[_Msg]:
    """Reviewer turns: submit_review, then end the turn."""
    return [
        tool_turn(
            "submit_review",
            {
                "verdict": verdict,
                "performance": "Real gain.",
                "complexity": "Small change.",
                "memory": "Unchanged.",
                "summary": summary,
            },
            tool_id=f"rv_{verdict}",
        ),
        text_turn("reviewed"),
    ]


def delegated(
    *worker_turns: Any,
    task: str = "Apply the change.",
    supervisor_summary: str = "Delegated the change.",
    review: str | None = None,
) -> list[Any]:
    """One supervisor attempt that delegates once: ``worker_turns`` are the
    worker conversation's turns. Pass ``review`` (a verdict) when the
    candidate will be measured with verify passing, which triggers the
    advisory review."""
    seq: list[Any] = [
        tool_turn("delegate_to_worker", {"task": task}, tool_id="dl_1"),
        *worker_turns,
        text_turn(supervisor_summary),
    ]
    if review is not None:
        seq += review_turns(review)
    return seq
