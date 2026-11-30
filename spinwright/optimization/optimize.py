from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from spinwright import platform as platform_mod
from spinwright.config import Config
from spinwright.llm.providers.base import Provider
from spinwright.llm.dispatch import ConversationResult, ToolDefinition, run_conversation
from spinwright.measurement import callgrind as callgrind_mod
from spinwright.measurement import walltime
from spinwright.measurement.runner import DriverError
from spinwright.measurement.types import CallgrindResult, VerifyResult, WalltimeResult
from spinwright.repo import venv as venv_mod
from spinwright.repo import workspace as workspace_mod
from spinwright.repo.workspace import Workspace
from spinwright.tools import git, registry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FocusHint:
    """A specific function the orchestrator wants the LLM to start with.

    ``qualname`` is best-effort — cProfile reports a bare ``funcname`` plus
    ``filename`` and ``lineno``; the orchestrator may not be able to derive
    a dotted module path reliably (e.g., functions inside conditional blocks).
    """

    funcname: str
    filename: str
    lineno: int
    qualname: str | None = None  # Best-effort dotted name; may be None.
    cumtime_seconds: float | None = None  # From the picking profile, if any.
    explored_key: str = ""  # Stable key for `explored` membership.


@dataclass
class OptimizationResult:
    accepted: bool
    nodeid_or_extraction: str
    baseline_walltime: WalltimeResult | None
    candidate_walltime: WalltimeResult | None
    baseline_callgrind: CallgrindResult | None
    candidate_callgrind: CallgrindResult | None
    candidate_verify: VerifyResult | None
    relative_improvement: float | None  # primary metric (see gate_metric)
    relative_walltime_improvement: float | None
    relative_callgrind_improvement: float | None
    gate_metric: str  # "callgrind_instructions" | "walltime_median" | "none"
    threshold: float
    diff: str
    commit_sha: str | None
    rejection_reason: str | None
    conversation: ConversationResult | None
    extraction_path: Path
    reverted_paths: list[str] = field(default_factory=list)


def optimize_once(
    *,
    ws: Workspace,
    extraction_path: Path,
    config: Config,
    provider: Provider,
    model: str,
    focus_hint: FocusHint | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> OptimizationResult:
    """Run one round of the optimization agent against ``extraction_path``.

    Workflow:
      1. Measure baseline wallclock + verify.
      2. Drive the LLM optimization conversation (profile, propose, edit, sanity).
      3. Measure candidate wallclock + verify.
      4. If verify passes AND median-walltime improvement >= threshold: commit
         the LLM's edits on the working branch.
      5. Otherwise: revert all tracked changes and report.

    The baseline measurement is always taken before the LLM is invoked so
    the LLM's view of "what counts as improvement" matches the orchestrator's.
    """
    emit = on_progress or (lambda _msg: None)
    venv_python = venv_mod.python_executable(ws)
    threshold = config.measurement.improvement_threshold
    repeats = config.measurement.walltime_repeats

    emit("measuring baseline (walltime + callgrind)…")
    baseline_wt, baseline_vr, baseline_cg, callgrind_disabled_reason = _dual_measure(
        venv_python,
        extraction_path,
        repeats=repeats,
        cwd=ws.repo_dir,
        config=config,
    )
    if not baseline_vr.passed:
        return OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=baseline_wt,
            candidate_walltime=None,
            baseline_callgrind=baseline_cg,
            candidate_callgrind=None,
            candidate_verify=baseline_vr,
            relative_improvement=None,
            relative_walltime_improvement=None,
            relative_callgrind_improvement=None,
            gate_metric="none",
            threshold=threshold,
            diff="",
            commit_sha=None,
            rejection_reason="baseline verify() failed before any edits were made",
            conversation=None,
            extraction_path=extraction_path,
        )

    tools = registry.build_optimization_tools(
        workspace_root=ws.root,
        repo_dir=ws.repo_dir,
        venv_python=venv_python,
        extraction_path=extraction_path,
        profile_default_iterations=config.measurement.walltime_repeats * 200,
    )
    primary_metric = (
        "callgrind_instructions" if baseline_cg is not None else "walltime_median"
    )
    system_prompt = _build_system_prompt(
        threshold=threshold,
        primary_metric=primary_metric,
        focus_hint=focus_hint,
        tools=tools,
    )
    user_message = _build_user_message(
        extraction_path=extraction_path,
        baseline_wt=baseline_wt,
        baseline_cg=baseline_cg,
        callgrind_disabled_reason=callgrind_disabled_reason,
        focus_hint=focus_hint,
    )
    emit(
        f"running optimization agent on {provider.name}/{model} "
        f"(up to {config.budget.max_extraction_turns} turns)…"
    )
    # Snapshot untracked files so new modules the agent creates can be told
    # apart from pre-existing ones and included in (or reverted from) the patch.
    untracked_before = git.git_untracked(ws.repo_dir)
    conversation = run_conversation(
        provider,
        model=model,
        system=system_prompt,
        initial_user_message=user_message,
        tools=tools,
        max_turns=config.budget.max_extraction_turns,  # reuse extraction turn cap for now
        on_progress=on_progress,
    )
    emit(
        f"agent finished: {conversation.stop_reason} "
        f"after {len(conversation.turns)} turns, "
        f"{conversation.output_tokens} output tokens"
    )

    new_paths = sorted(git.git_untracked(ws.repo_dir) - untracked_before)
    diff = git.git_diff(ws.repo_dir, new_paths)

    if not diff.strip():
        return OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=baseline_wt,
            candidate_walltime=None,
            baseline_callgrind=baseline_cg,
            candidate_callgrind=None,
            candidate_verify=None,
            relative_improvement=None,
            relative_walltime_improvement=None,
            relative_callgrind_improvement=None,
            gate_metric=primary_metric,
            threshold=threshold,
            diff="",
            commit_sha=None,
            rejection_reason=f"conversation ended ({conversation.stop_reason}) without applying any edits",
            conversation=conversation,
            extraction_path=extraction_path,
        )

    emit("measuring candidate (walltime + callgrind)…")
    try:
        candidate_wt, candidate_vr, candidate_cg, _ = _dual_measure(
            venv_python,
            extraction_path,
            repeats=repeats,
            cwd=ws.repo_dir,
            config=config,
            callgrind_enabled=(baseline_cg is not None),
        )
    except DriverError as e:
        # The LLM's edit broke the extraction (import error, syntax error,
        # whatever). Treat as a rejected candidate and revert cleanly.
        revert = git.git_revert_all(ws.repo_dir, new_paths)
        return OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=baseline_wt,
            candidate_walltime=None,
            baseline_callgrind=baseline_cg,
            candidate_callgrind=None,
            candidate_verify=VerifyResult(
                passed=False,
                error=f"candidate measurement failed (driver rc={e.returncode}): "
                f"{(e.stderr or e.stdout)[-500:]}",
            ),
            relative_improvement=None,
            relative_walltime_improvement=None,
            relative_callgrind_improvement=None,
            gate_metric=primary_metric,
            threshold=threshold,
            diff=diff,
            commit_sha=None,
            rejection_reason="candidate measurement crashed — likely broken edit",
            conversation=conversation,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
        )
    rel_wt = _relative_walltime_improvement(baseline_wt, candidate_wt)
    rel_cg = _relative_callgrind_improvement(baseline_cg, candidate_cg)
    rel_primary = rel_cg if primary_metric == "callgrind_instructions" else rel_wt
    gate_metric = primary_metric

    if not candidate_vr.passed:
        revert = git.git_revert_all(ws.repo_dir, new_paths)
        return OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=baseline_wt,
            candidate_walltime=candidate_wt,
            baseline_callgrind=baseline_cg,
            candidate_callgrind=candidate_cg,
            candidate_verify=candidate_vr,
            relative_improvement=rel_primary,
            relative_walltime_improvement=rel_wt,
            relative_callgrind_improvement=rel_cg,
            gate_metric=gate_metric,
            threshold=threshold,
            diff=diff,
            commit_sha=None,
            rejection_reason="candidate verify() failed",
            conversation=conversation,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
        )

    if rel_primary is None or rel_primary < threshold:
        revert = git.git_revert_all(ws.repo_dir, new_paths)
        reason = (
            f"{_metric_label(gate_metric)} improvement {rel_primary:.2%} is below threshold {threshold:.0%}"
            if rel_primary is not None
            else "could not compute improvement"
        )
        return OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=baseline_wt,
            candidate_walltime=candidate_wt,
            baseline_callgrind=baseline_cg,
            candidate_callgrind=candidate_cg,
            candidate_verify=candidate_vr,
            relative_improvement=rel_primary,
            relative_walltime_improvement=rel_wt,
            relative_callgrind_improvement=rel_cg,
            gate_metric=gate_metric,
            threshold=threshold,
            diff=diff,
            commit_sha=None,
            rejection_reason=reason,
            conversation=conversation,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
        )

    # Accept: figure out which files changed, commit.
    changed_paths = _diff_paths(ws.repo_dir, diff)
    commit_msg = (
        f"spinwright: optimize {extraction_path.name} "
        f"(-{rel_primary:.0%} {_metric_label(gate_metric)})"
    )
    sha = workspace_mod.commit(ws, changed_paths, commit_msg)
    return OptimizationResult(
        accepted=True,
        nodeid_or_extraction=str(extraction_path),
        baseline_walltime=baseline_wt,
        candidate_walltime=candidate_wt,
        baseline_callgrind=baseline_cg,
        candidate_callgrind=candidate_cg,
        candidate_verify=candidate_vr,
        relative_improvement=rel_primary,
        relative_walltime_improvement=rel_wt,
        relative_callgrind_improvement=rel_cg,
        gate_metric=gate_metric,
        threshold=threshold,
        diff=diff,
        commit_sha=sha,
        rejection_reason=None,
        conversation=conversation,
        extraction_path=extraction_path,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dual_measure(
    venv_python: Path,
    extraction_path: Path,
    *,
    repeats: int,
    cwd: Path,
    config: Config,
    callgrind_enabled: bool | None = None,
) -> tuple[WalltimeResult, VerifyResult, CallgrindResult | None, str | None]:
    """Run walltime + (Linux) Callgrind on the same extraction. Returns
    (walltime, verify, callgrind_or_none, callgrind_disabled_reason).

    ``callgrind_enabled``: tri-state. None → "try if Linux"; True → "must try
    (used for candidate after baseline succeeded)"; False → skip entirely.
    """
    wt, vr = walltime.measure(
        venv_python,
        extraction_path,
        repeats=repeats,
        cwd=cwd,
    )
    if not vr.passed or callgrind_enabled is False:
        return wt, vr, None, None
    if callgrind_enabled is None and not platform_mod.is_linux():
        return wt, vr, None, "macOS — Linux-only metric"
    try:
        cg, cg_vr = callgrind_mod.measure_callgrind(
            venv_python,
            extraction_path,
            valgrind_path=config.measurement.callgrind_path,
            autoscale_min_instructions=config.measurement.autoscale_min_instructions,
            cwd=cwd,
        )
    except callgrind_mod.CallgrindUnavailable as e:
        return wt, vr, None, str(e)
    # If callgrind's verify disagrees (rare — would indicate flaky verify), prefer
    # the strict failure so the caller sees the discrepancy.
    if not cg_vr.passed:
        return wt, cg_vr, None, "callgrind run failed verify"
    return wt, vr, cg, None


def _relative_walltime_improvement(
    baseline: WalltimeResult | None, candidate: WalltimeResult | None
) -> float | None:
    if baseline is None or candidate is None or baseline.median_seconds <= 0:
        return None
    return (
        baseline.median_seconds - candidate.median_seconds
    ) / baseline.median_seconds


def _relative_callgrind_improvement(
    baseline: CallgrindResult | None, candidate: CallgrindResult | None
) -> float | None:
    if baseline is None or candidate is None or baseline.instructions <= 0:
        return None
    return (baseline.instructions - candidate.instructions) / baseline.instructions


def _metric_label(gate_metric: str) -> str:
    return {
        "callgrind_instructions": "Callgrind instructions",
        "walltime_median": "median walltime",
        "none": "(no metric)",
    }.get(gate_metric, gate_metric)


def _diff_paths(repo_dir: Path, diff: str) -> list[Path]:
    """Pull the paths mentioned in `git diff HEAD` lines like ``diff --git a/X b/X``."""
    paths: list[Path] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            # "diff --git a/<path> b/<path>"
            parts = line.split()
            if len(parts) >= 4 and parts[2].startswith("a/"):
                rel = parts[2][2:]
                paths.append((repo_dir / rel).resolve())
    return paths


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


_SYSTEM_PROMPT_TEMPLATE = """\
You are Spinwright's optimization agent. You have ONE shot at proposing a
patch that makes the extraction's `run()` faster, with the verify() check
still passing. While the code in `run()` is used for measurement, consider
performance enhancements in the broader context of different scales of inputs
and how the routine is used, i.e., do not narrowly enhance just for the specific
configuration of `run()`.

The orchestrator measures `run(state)` before and after your changes. The
primary metric on this run is {primary_metric_label}; to be accepted, your
patch must reduce it by at least {threshold:.0%} without breaking verify().
({callgrind_note})

Tools available (each tool's full JSON Schema is sent alongside this prompt):
{tools_section}

Rules:
- Pure-Python edits only. No new C extensions, no Cython, no Rust. Swapping
  a pure-Python implementation for an already-available stdlib or NumPy
  equivalent IS allowed.
- Do not modify the test's public API or the extraction's `setup` / `run` /
  `verify` signatures.
- Do not weaken or change `verify()`. If your edit makes verify fail, you
  need a different edit, not a different verify.
- Sanity-check with run_python before ending the turn. If sanity fails,
  either fix it or revert before ending the turn.
- One round: end the turn after you're confident in your change OR after
  you've decided no improvement is available (in which case explicitly say
  so and call git_revert_all to leave the tree clean).

End the turn with a brief one-sentence summary of what you changed and why.
"""


def _build_system_prompt(
    *,
    threshold: float,
    primary_metric: str,
    focus_hint: FocusHint | None,
    tools: list[ToolDefinition],
) -> str:
    label = _metric_label(primary_metric)
    note = (
        "Callgrind is the canonical gate (deterministic across runs); "
        "median wallclock is reported as sanity."
        if primary_metric == "callgrind_instructions"
        else "Callgrind isn't available here (macOS or missing valgrind); "
        "median wallclock with timeit.autorange best-of-K is the gate."
    )
    base = _SYSTEM_PROMPT_TEMPLATE.format(
        threshold=threshold,
        primary_metric_label=label,
        callgrind_note=note,
        tools_section=_format_tools_section(tools),
    )
    if focus_hint is not None:
        base += (
            "\n\nThe orchestrator picked a starting focus for you based on "
            "the current profile (see the user message). Spend your edit budget "
            "on that function or its in-package callees. If you can see a clearly "
            "better hotspot elsewhere, you may switch — but say why in your "
            "final summary."
        )
    return base


def _format_tools_section(tools: list[ToolDefinition]) -> str:
    """Render the agent-visible tool list from the registry. Keeping prompt and
    schema in lockstep means description edits land in one place (the registry)
    rather than drifting between the prose here and the JSON schemas the model
    sees — and adding a tool no longer requires a prose update."""
    if not tools:
        return "(none)"
    return "\n".join(f"- `{t.name}` — {' '.join(t.description.split())}" for t in tools)


def _build_user_message(
    *,
    extraction_path: Path,
    baseline_wt: WalltimeResult,
    baseline_cg: CallgrindResult | None,
    callgrind_disabled_reason: str | None,
    focus_hint: FocusHint | None = None,
) -> str:
    lines = [
        f"Extraction to optimize: `{extraction_path}`",
        "",
        f"Baseline wallclock (best of {baseline_wt.repeats}, "
        f"{baseline_wt.iterations_per_repeat} iters/repeat):",
        f"- best:   {baseline_wt.best_seconds * 1e6:.2f} us",
        f"- median: {baseline_wt.median_seconds * 1e6:.2f} us",
        f"- stddev: {baseline_wt.stddev_seconds * 1e6:.2f} us",
    ]
    if baseline_cg is not None:
        lines.extend(
            [
                "",
                "Baseline Callgrind (per-call instructions, two-run subtraction):",
                f"- instructions:  {baseline_cg.instructions:,}",
                f"- autoscale N:   {baseline_cg.autoscale_iterations:,}",
            ]
        )
    elif callgrind_disabled_reason:
        lines.extend(["", f"(Callgrind disabled: {callgrind_disabled_reason})"])
    if focus_hint is not None:
        lines.extend(
            ["", "Focus suggested by the orchestrator (top of current profile):"]
        )
        if focus_hint.qualname:
            lines.append(f"- qualname:    `{focus_hint.qualname}`")
        lines.append(f"- function:    `{focus_hint.funcname}`")
        lines.append(f"- file:        `{focus_hint.filename}`")
        lines.append(f"- line:        {focus_hint.lineno}")
        if focus_hint.cumtime_seconds is not None:
            lines.append(
                f"- cumtime:     {focus_hint.cumtime_seconds * 1e6:.2f} us (cumulative across iterations)"
            )
    lines.extend(
        [
            "",
            "Start by reading the focus function (use `read_source` with its "
            "qualname, or `profile_cprofile` if you want to see the full ranking). "
            "Propose ONE edit, sanity-check it with run_python, and end the turn.",
        ]
    )
    return "\n".join(lines)
