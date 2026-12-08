"""Supervisor reviews (advisory).

Two reviews, both run by the supervisor model and both advisory, so neither
changes what the measured gate or the sanity check decided:

* ``review_patch``: after a candidate patch has been measured and verify()
  passed, judge whether the enhancement is worth merging, weighing the
  measured performance gain against added complexity and memory use.
* ``review_extraction``: after the worker writes a harness that passes the
  sanity check, judge whether it faithfully measures the original test.

Each review answers through a single "submit" tool so the verdict is
structured whatever the provider. If the model never calls it, its final text
is kept as the summary with ``verdict="unknown"``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from spinwright.llm.dispatch import ConversationResult, ToolDefinition, run_conversation
from spinwright.llm.factory import ModelRoles
from spinwright.measurement.types import CallgrindResult, WalltimeResult
from spinwright.tools import source

PATCH_VERDICTS = ("recommend", "neutral", "not_recommended")
EXTRACTION_VERDICTS = ("approve", "revise")

# Cap on diff text sent to the reviewer, to bound tokens on huge patches.
_MAX_DIFF_CHARS = 40_000


@dataclass
class PatchReview:
    verdict: str  # one of PATCH_VERDICTS, or "unknown" / "error"
    performance: str = ""
    complexity: str = ""
    memory: str = ""
    summary: str = ""
    error: str | None = None
    conversation: ConversationResult | None = None


@dataclass
class ExtractionReview:
    verdict: str  # one of EXTRACTION_VERDICTS, or "unknown" / "error"
    feedback: str = ""
    error: str | None = None
    conversation: ConversationResult | None = None


# ---------------------------------------------------------------------------
# Patch review
# ---------------------------------------------------------------------------


def review_patch(
    *,
    models: ModelRoles,
    diff: str,
    baseline_wt: WalltimeResult | None,
    candidate_wt: WalltimeResult | None,
    baseline_cg: CallgrindResult | None,
    candidate_cg: CallgrindResult | None,
    gate_metric: str,
    threshold: float,
    accepted: bool,
    gating: bool = False,
    focus_label: str | None,
    agent_summary: str,
    venv_python: Path,
    max_turns: int,
    max_minutes: float = 0,
    on_progress: Callable[[str], None] | None = None,
    measurement_passed: bool | None = None,
    outcome_note: str | None = None,
) -> PatchReview:
    """Review a measured patch. ``max_turns`` and ``max_minutes`` (0: no
    time limit) bound the conversation; as either nears, the reviewer is told
    to submit its verdict from what it has read. Cut off without a verdict,
    the review records ``unknown``."""
    captured: dict = {}

    def _submit(args: dict) -> str:
        captured.update(args)
        return "Review recorded. End your turn."

    tools = [
        _read_source_tool(venv_python),
        ToolDefinition(
            name="submit_review",
            description="Record your review of the patch. Call exactly once.",
            input_schema={
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": list(PATCH_VERDICTS)},
                    "performance": {
                        "type": "string",
                        "description": "Is the measured gain real and general (input sizes, call patterns)?",
                    },
                    "complexity": {
                        "type": "string",
                        "description": "Added complexity / maintainability / risk.",
                    },
                    "memory": {
                        "type": "string",
                        "description": "Memory impact, using the measured peak memory.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "2-4 sentence overall judgment for a human reviewer.",
                    },
                },
                "required": [
                    "verdict",
                    "performance",
                    "complexity",
                    "memory",
                    "summary",
                ],
                "additionalProperties": False,
            },
            handler=_submit,
        ),
    ]
    message = _patch_review_message(
        diff=diff,
        baseline_wt=baseline_wt,
        candidate_wt=candidate_wt,
        baseline_cg=baseline_cg,
        candidate_cg=candidate_cg,
        gate_metric=gate_metric,
        threshold=threshold,
        measurement_passed=accepted
        if measurement_passed is None
        else measurement_passed,
        focus_label=focus_label,
        agent_summary=agent_summary,
        outcome_note=outcome_note,
    )
    try:
        conv = run_conversation(
            models.supervisor.provider,
            model=models.supervisor.model_id,
            system=_patch_review_system(gating=gating),
            initial_user_message=message,
            tools=tools,
            max_turns=max_turns,
            on_progress=on_progress,
            deadline=time.monotonic() + max_minutes * 60 if max_minutes > 0 else None,
            wrap_up_note=_REVIEW_WRAP_UP,
            wrap_up_turns=2,
            wrap_up_seconds=min(180.0, max_minutes * 60 / 3),
            require_tool="submit_review",
        )
    except Exception as e:  # noqa: BLE001 — advisory; never fail the attempt
        return PatchReview(verdict="error", error=f"{type(e).__name__}: {e}")
    if captured.get("verdict") in PATCH_VERDICTS:
        return PatchReview(
            verdict=captured["verdict"],
            performance=str(captured.get("performance", "")),
            complexity=str(captured.get("complexity", "")),
            memory=str(captured.get("memory", "")),
            summary=str(captured.get("summary", "")),
            conversation=conv,
        )
    return PatchReview(verdict="unknown", summary=conv.final_text, conversation=conv)


_PATCH_REVIEW_SYSTEM = """\
You are Spinwright's senior reviewer. A performance patch to a Python package
has been written and measured by the orchestrator. __ROLE__ It is shown to the
human maintainer deciding whether to merge.

Judge whether the enhancement is worth it, weighing:
- Performance: the measured gain (Callgrind instructions are deterministic;
  wall time is noisier). Is it likely to hold across input sizes and real
  call patterns, or is it tuned to the benchmark?
- Complexity: added code, readability, maintainability, and risk of
  behavior changes or edge-case bugs (dtypes, empty inputs, mutation,
  ordering, error messages).
- Memory: use the measured peak memory per call (baseline vs candidate) and
  what the code does (caches, copies, preallocation).

The diff and measurements are in the message. You may use `read_source`
for surrounding code, but only what the judgment needs (a few functions):
everything you read is re-sent each turn, and the review has a small turn
and time budget. Then call `submit_review` exactly once:
- `recommend`: clearly worth merging.
- `neutral`: a reasonable trade-off either way, or too small to matter.
- `not_recommended`: the costs outweigh the gain, or it's risky.
Be concrete and brief. End your turn after submitting.
"""

_REVIEW_WRAP_UP = (
    "The review is almost out of turns or time. Call `submit_review` now with "
    "your verdict based on what you have read; don't read more source."
)

_ROLE_ADVISORY = (
    "Your review is advisory: it does not change whether the patch is accepted."
)
_ROLE_GATING = (
    "Your verdict is part of the gate: a patch that cleared the measurement "
    "threshold is still rejected if you say `not_recommended`. Use it for "
    "patches that are incorrect or risky for real callers (behavior or "
    "dtype changes, precision loss, edge-case bugs that verify() doesn't "
    "cover) or whose costs clearly outweigh the gain; use `neutral` for "
    "reasonable trade-offs."
)


def _patch_review_system(*, gating: bool) -> str:
    return _PATCH_REVIEW_SYSTEM.replace(
        "__ROLE__", _ROLE_GATING if gating else _ROLE_ADVISORY
    )


def _patch_review_message(
    *,
    diff: str,
    baseline_wt: WalltimeResult | None,
    candidate_wt: WalltimeResult | None,
    baseline_cg: CallgrindResult | None,
    candidate_cg: CallgrindResult | None,
    gate_metric: str,
    threshold: float,
    measurement_passed: bool,
    focus_label: str | None,
    agent_summary: str,
    outcome_note: str | None = None,
) -> str:
    lines = [
        f"Measurement gate: {'passed' if measurement_passed else 'NOT passed'} "
        f"(metric {gate_metric}, threshold {threshold:.0%} improvement).",
    ]
    if outcome_note:
        lines += ["", outcome_note.strip()]
    if focus_label:
        lines.append(f"Profiled focus: `{focus_label}`")
    lines += ["", "Measurements (per run() call, baseline → candidate):"]
    if baseline_wt and candidate_wt:
        lines.append(
            f"- median wall time: {baseline_wt.median_seconds * 1e6:.2f} us → "
            f"{candidate_wt.median_seconds * 1e6:.2f} us "
            f"({_pct(baseline_wt.median_seconds, candidate_wt.median_seconds)})"
        )
        if (
            baseline_wt.peak_memory_bytes is not None
            and candidate_wt.peak_memory_bytes is not None
        ):
            lines.append(
                f"- peak memory: {_fmt_bytes(baseline_wt.peak_memory_bytes)} → "
                f"{_fmt_bytes(candidate_wt.peak_memory_bytes)} "
                f"({_pct(baseline_wt.peak_memory_bytes, candidate_wt.peak_memory_bytes)})"
            )
    if baseline_cg and candidate_cg:
        lines.append(
            f"- Callgrind instructions: {baseline_cg.instructions:,} → "
            f"{candidate_cg.instructions:,} "
            f"({_pct(baseline_cg.instructions, candidate_cg.instructions)})"
        )
    if agent_summary.strip():
        lines += ["", "Optimizing agent's summary:", agent_summary.strip()]
    shown = diff if len(diff) <= _MAX_DIFF_CHARS else diff[:_MAX_DIFF_CHARS]
    lines += ["", "Diff:", "```diff", shown.rstrip(), "```"]
    if len(diff) > _MAX_DIFF_CHARS:
        lines.append(f"(diff truncated; {len(diff):,} chars total)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Extraction review
# ---------------------------------------------------------------------------


def review_extraction(
    *,
    models: ModelRoles,
    nodeid: str,
    test_source: str,
    harness_source: str,
    venv_python: Path,
    max_turns: int,
    on_progress: Callable[[str], None] | None = None,
) -> ExtractionReview:
    captured: dict = {}

    def _submit(args: dict) -> str:
        captured.update(args)
        return "Review recorded. End your turn."

    tools = [
        _read_source_tool(venv_python),
        ToolDefinition(
            name="submit_extraction_review",
            description="Record your review of the harness. Call exactly once.",
            input_schema={
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": list(EXTRACTION_VERDICTS)},
                    "feedback": {
                        "type": "string",
                        "description": (
                            "For `revise`: specific, actionable changes for the "
                            "author. For `approve`: one or two sentences on why."
                        ),
                    },
                },
                "required": ["verdict", "feedback"],
                "additionalProperties": False,
            },
            handler=_submit,
        ),
    ]
    message = "\n".join(
        [
            f"Original test `{nodeid}`:",
            "```python",
            test_source.rstrip(),
            "```",
            "",
            "Harness (already passed a setup → run → verify sanity check):",
            "```python",
            harness_source.rstrip(),
            "```",
        ]
    )
    try:
        conv = run_conversation(
            models.supervisor.provider,
            model=models.supervisor.model_id,
            system=_EXTRACTION_REVIEW_SYSTEM,
            initial_user_message=message,
            tools=tools,
            max_turns=max_turns,
            on_progress=on_progress,
        )
    except Exception as e:  # noqa: BLE001 — advisory; never fail extraction
        return ExtractionReview(verdict="error", error=f"{type(e).__name__}: {e}")
    if captured.get("verdict") in EXTRACTION_VERDICTS:
        return ExtractionReview(
            verdict=captured["verdict"],
            feedback=str(captured.get("feedback", "")),
            conversation=conv,
        )
    return ExtractionReview(
        verdict="unknown", feedback=conv.final_text, conversation=conv
    )


_EXTRACTION_REVIEW_SYSTEM = """\
You are Spinwright's senior reviewer. A worker model converted a pytest test
into a measurement harness with `setup() -> dict`, `run(state)` (the hot path,
timed many times) and `verify(state)` (correctness, run once). Check that the
harness faithfully measures what the test exercises:
- `run()` calls the same package code paths as the test, doing real work
  (not a re-implementation), with no assertions or prints.
- `verify()` keeps the substance of the original assertions.
- `setup()` is deterministic (seeded RNGs), with no I/O or network.
- Any scale-up of the inputs is sensible and keeps the same code paths.
- `run()` doesn't mutate state in a way that changes later calls.

You may use `read_source` to inspect package code. Then call
`submit_extraction_review` once: `approve`, or `revise` with specific,
actionable feedback. Don't ask for cosmetic changes. End your turn after
submitting.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_source_tool(venv_python: Path) -> ToolDefinition:
    return ToolDefinition(
        name="read_source",
        description="Resolve a dotted qualname to its source code, file, and line range.",
        input_schema={
            "type": "object",
            "properties": {"qualname": {"type": "string"}},
            "required": ["qualname"],
            "additionalProperties": False,
        },
        handler=lambda args: source.read_source(
            venv_python=venv_python, qualname=args["qualname"]
        ),
    )


def _pct(before: float, after: float) -> str:
    if not before:
        return "n/a"
    return f"{(after - before) / before:+.1%}"


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def review_to_dict(review: PatchReview | ExtractionReview | None) -> dict | None:
    """Serializable form without the (large) conversation."""
    if review is None:
        return None
    d = asdict(review)
    d.pop("conversation", None)
    return d
