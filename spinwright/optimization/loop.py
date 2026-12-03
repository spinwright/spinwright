from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from spinwright.config import Config
from spinwright.llm.factory import ModelRoles
from spinwright.llm.dispatch import ConversationResult
from spinwright.measurement.runner import DriverError
from spinwright.measurement.types import CallgrindResult, VerifyResult, WalltimeResult
from spinwright.optimization.optimize import (
    FocusHint,
    OptimizationResult,
    _dual_measure,
    optimize_once,
)
from spinwright.optimization import reference as reference_mod
from spinwright.profiling import cprofile
from spinwright.repo import venv as venv_mod
from spinwright.repo.workspace import Workspace


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopBaseline:
    walltime: WalltimeResult
    callgrind: CallgrindResult | None
    callgrind_disabled_reason: str | None
    verify: VerifyResult


@dataclass
class LoopResult:
    success: bool
    extraction_path: Path
    baseline: LoopBaseline | None
    iterations: list[OptimizationResult]
    accepted_indices: list[int]
    final_walltime: WalltimeResult | None
    final_callgrind: CallgrindResult | None
    explored: list[str]
    stop_reason: str
    spent_tokens: int = 0
    # Per-role split of spent_tokens (supervisor includes reviews).
    supervisor_tokens: int = 0
    worker_tokens: int = 0
    elapsed_seconds: float = 0.0
    failure_reason: str | None = None

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_indices)


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


def run_loop(
    *,
    ws: Workspace,
    extraction_path: Path,
    config: Config,
    models: ModelRoles,
    on_progress: Callable[[str], None] | None = None,
) -> LoopResult:
    """Iterate optimize_once until budgets exhaust or no more candidates.

    Per-iteration loop:
      1. Profile current state via cProfile (in the target venv).
      2. Pick the hottest user-code function (under ``ws.repo_dir``) whose
         explored_key isn't in the ``explored`` set yet.
      3. Run ``optimize_once`` with that focus_hint.
      4. Add the focus to ``explored`` (accepted or not, so it isn't
         re-selected).
      5. If accepted: record, refresh baseline to the candidate's
         measurements. Continue.

    Stops when:
      - No candidate survives the explored filter.
      - ``budget.max_patches_proposed`` iterations have been attempted.
      - Cumulative token usage reaches ``budget.tokens_per_run`` — checked
         before each iteration so an in-flight conversation is never cut off,
         captured as ``stop_reason="token_budget_exhausted"``. A non-positive
         ``tokens_per_run`` disables the check (unlimited).
      - Wall-clock elapsed (measured from the start of this call, baseline
         included) reaches ``budget.max_wall_clock_minutes`` — checked before
         each iteration, so a new iteration never starts past the deadline but
         an in-flight one runs to completion (actual stop may overshoot by one
         iteration). Captured as ``stop_reason="wall_clock_exhausted"``. A
         non-positive ``max_wall_clock_minutes`` disables the check. Whatever
         baseline and accepted patches exist at that point are preserved in the
         returned ``LoopResult``.
      - The candidate profile fails (e.g., user-edit broke import) — captured
         as ``stop_reason="infrastructure_error"``.
    """
    emit = on_progress or (lambda _msg: None)
    start_monotonic = time.monotonic()
    venv_python = venv_mod.python_executable(ws)
    repo_dir_resolved = ws.repo_dir.resolve()

    emit("loop: measuring initial baseline…")
    base_wt, base_vr, base_cg, cg_disabled = _dual_measure(
        venv_python,
        extraction_path,
        repeats=config.measurement.walltime_repeats,
        cwd=ws.repo_dir,
        config=config,
    )
    baseline = LoopBaseline(
        walltime=base_wt,
        callgrind=base_cg,
        callgrind_disabled_reason=cg_disabled,
        verify=base_vr,
    )
    if not base_vr.passed:
        return LoopResult(
            success=False,
            extraction_path=extraction_path,
            baseline=baseline,
            iterations=[],
            accepted_indices=[],
            final_walltime=base_wt,
            final_callgrind=base_cg,
            explored=[],
            stop_reason="baseline_verify_failed",
            elapsed_seconds=time.monotonic() - start_monotonic,
            failure_reason="baseline verify() failed before any iteration ran",
        )

    # The gate's reference: the unchanged code. Measured separately only
    # when HEAD already carries earlier accepted patches; otherwise it is
    # this loop's initial baseline, used once a patch has been accepted.
    reference = reference_mod.measure_unchanged(
        ws, extraction_path, config, on_progress=emit
    )
    iterations: list[OptimizationResult] = []
    accepted_indices: list[int] = []
    explored: list[str] = []
    current_wt = base_wt
    current_cg = base_cg
    max_iters = config.budget.max_patches_proposed
    token_budget = config.budget.tokens_per_run
    wall_clock_budget_seconds = config.budget.max_wall_clock_minutes * 60
    spent_tokens = 0
    supervisor_tokens = 0
    worker_tokens = 0
    stop_reason = "max_iterations"

    for i in range(max_iters):
        if token_budget > 0 and spent_tokens >= token_budget:
            emit(
                f"loop: stopping — token budget reached "
                f"({spent_tokens:,} / {token_budget:,})"
            )
            stop_reason = "token_budget_exhausted"
            break
        if (
            wall_clock_budget_seconds > 0
            and time.monotonic() - start_monotonic >= wall_clock_budget_seconds
        ):
            emit(
                f"loop: stopping — wall-clock budget reached "
                f"({time.monotonic() - start_monotonic:.0f}s / "
                f"{wall_clock_budget_seconds:.0f}s)"
            )
            stop_reason = "wall_clock_exhausted"
            break
        emit(f"iteration {i + 1}/{max_iters}: profiling hotspots…")
        try:
            prof = cprofile.profile_cprofile(
                venv_python,
                extraction_path,
                iterations=200,
                cwd=ws.repo_dir,
            )
        except DriverError as e:
            emit(f"iteration {i + 1}/{max_iters}: profiling failed — {e}")
            stop_reason = "infrastructure_error"
            iterations.append(
                _failed_iteration(
                    extraction_path,
                    current_wt,
                    current_cg,
                    f"cProfile driver failed: {e}",
                )
            )
            break

        focus = select_focus(
            prof,
            repo_dir_resolved,
            explored,
            corpus_dir=config.corpus.dir,
        )
        if focus is None:
            emit(f"iteration {i + 1}/{max_iters}: no remaining bottlenecks")
            stop_reason = "no_remaining_bottlenecks"
            break

        focus_label = focus.qualname or focus.funcname
        cumtime_us = (
            f" (cumtime {focus.cumtime_seconds * 1e6:.0f}us)"
            if focus.cumtime_seconds is not None
            else ""
        )
        emit(f"iteration {i + 1}/{max_iters}: focus → {focus_label}{cumtime_us}")
        result = optimize_once(
            ws=ws,
            extraction_path=extraction_path,
            config=config,
            models=models,
            focus_hint=focus,
            on_progress=on_progress,
            explored=tuple(explored),
            reference=reference
            or (
                reference_mod.Reference(
                    walltime=base_wt, callgrind=base_cg, label="unchanged code"
                )
                if accepted_indices
                else None
            ),
        )
        iterations.append(result)
        sup, wrk = attempt_tokens(result)
        supervisor_tokens += sup
        worker_tokens += wrk
        spent_tokens += sup + wrk
        # Mark the focus explored whatever the outcome, so an accepted focus
        # isn't re-selected on the next iteration.
        explored.append(focus.explored_key)
        # Also the attempt's final focus (after automatic descent / supervisor
        # refocus), so the next iteration doesn't pick it again either.
        if result.focus is not None and result.focus.explored_key not in explored:
            explored.append(result.focus.explored_key)

        if result.accepted:
            accepted_indices.append(i)
            if result.candidate_walltime is not None:
                current_wt = result.candidate_walltime
            if result.candidate_callgrind is not None:
                current_cg = result.candidate_callgrind
            delta = (
                f"{result.relative_improvement:+.2%}"
                if result.relative_improvement is not None
                else "n/a"
            )
            emit(
                f"iteration {i + 1}/{max_iters}: ACCEPT (primary {delta}); "
                f"spent {spent_tokens:,} tokens, "
                f"{time.monotonic() - start_monotonic:.0f}s elapsed"
            )
        else:
            reason = (
                (result.rejection_reason or "").splitlines()[0]
                if result.rejection_reason
                else "no improvement"
            )
            emit(
                f"iteration {i + 1}/{max_iters}: reject — {reason}; "
                f"spent {spent_tokens:,} tokens, "
                f"{time.monotonic() - start_monotonic:.0f}s elapsed"
            )

    return LoopResult(
        success=True,
        extraction_path=extraction_path,
        baseline=baseline,
        iterations=iterations,
        accepted_indices=accepted_indices,
        final_walltime=current_wt,
        final_callgrind=current_cg,
        explored=explored,
        stop_reason=stop_reason,
        spent_tokens=spent_tokens,
        supervisor_tokens=supervisor_tokens,
        worker_tokens=worker_tokens,
        elapsed_seconds=time.monotonic() - start_monotonic,
    )


# ---------------------------------------------------------------------------
# Focus selection
# ---------------------------------------------------------------------------


_FUNCNAME_BLACKLIST = {
    "<module>",
    "<genexpr>",
    "<listcomp>",
    "<setcomp>",
    "<dictcomp>",
    "<lambda>",
}


def select_focus(
    prof: cprofile.CProfileResult,
    repo_dir: Path,
    explored: list[str],
    *,
    corpus_dir: str = "spinwright",
) -> FocusHint | None:
    """Pick the top-cumtime entry that lives in the repo dir and hasn't been
    explored yet. Skips Python-internal funcnames and the extraction harness
    itself (the LLM should optimize the *target package*, not the harness).

    ``corpus_dir`` is the repo-relative path where extractions live; any file
    under it (at any depth) counts as harness. The match is on repo-relative
    path segments: a plain substring test would also reject every file when
    the workspace itself sits under a directory whose name contains the
    corpus name (e.g. ``~/src/spinwright-sf/repo/...``).
    """
    repo_str = str(repo_dir)
    explored_set = set(explored)
    corpus_parts = Path(corpus_dir.strip("/")).parts

    ranked = sorted(prof.entries, key=lambda e: e.cumtime, reverse=True)
    for entry in ranked:
        if not entry.filename or not entry.filename.startswith(repo_str):
            continue
        if entry.funcname in _FUNCNAME_BLACKLIST:
            continue
        rel_parts = Path(entry.filename[len(repo_str) :].lstrip("/")).parts
        if corpus_parts and rel_parts[: len(corpus_parts)] == corpus_parts:
            # The extraction harness itself; not what we want to optimize.
            continue
        key = _explored_key(entry.filename, entry.lineno, entry.funcname)
        if key in explored_set:
            continue
        return FocusHint(
            funcname=entry.funcname,
            filename=entry.filename,
            lineno=entry.lineno,
            qualname=_guess_qualname(entry.filename, entry.funcname, repo_dir),
            cumtime_seconds=entry.cumtime,
            explored_key=key,
        )
    return None


def attempt_tokens(result: OptimizationResult) -> tuple[int, int]:
    """(supervisor, worker) billable tokens for one attempt: the supervisor's
    conversation plus its patch review, and every worker delegation."""
    sup = _conversation_tokens(result.conversation)
    if result.review is not None:
        sup += _conversation_tokens(result.review.conversation)
    wrk = sum(_conversation_tokens(c) for c in result.worker_conversations)
    return sup, wrk


def _conversation_tokens(conv: ConversationResult | None) -> int:
    """Billable non-cache tokens an iteration's conversation used, counted
    against ``budget.tokens_per_run``. Sums fresh ``input_tokens`` (Anthropic
    reports cache hits separately under cache_read, so this already excludes
    them) and ``output_tokens``; cache creation/read tokens are deliberately
    omitted so the budget tracks full-price throughput. Returns 0 when the
    iteration ran no conversation (e.g. baseline verify failed before the LLM
    was invoked)."""
    if conv is None:
        return 0
    return conv.input_tokens + conv.output_tokens


def _explored_key(filename: str, lineno: int, funcname: str) -> str:
    return f"{filename}:{lineno}:{funcname}"


def _guess_qualname(filename: str, funcname: str, repo_dir: Path) -> str | None:
    """Build a dotted import path from a filename, best-effort.

    E.g., ``/repo/static_frame/core/index.py`` + ``_loc_to_iloc`` →
    ``static_frame.core.index._loc_to_iloc``. Returns None if the path
    structure doesn't look like a regular package layout.
    """
    try:
        rel = Path(filename).resolve().relative_to(repo_dir)
    except ValueError:
        return None
    parts = list(rel.with_suffix("").parts)
    if not parts:
        return None
    # Drop a trailing __init__ — `pkg/__init__.py` is `pkg`, not `pkg.__init__`.
    if parts[-1] == "__init__":
        parts.pop()
    if not parts:
        return None
    return ".".join(parts + [funcname])


def _failed_iteration(
    extraction_path: Path,
    wt: WalltimeResult | None,
    cg: CallgrindResult | None,
    reason: str,
) -> OptimizationResult:
    return OptimizationResult(
        accepted=False,
        nodeid_or_extraction=str(extraction_path),
        baseline_walltime=wt,
        candidate_walltime=None,
        baseline_callgrind=cg,
        candidate_callgrind=None,
        candidate_verify=None,
        relative_improvement=None,
        relative_walltime_improvement=None,
        relative_callgrind_improvement=None,
        gate_metric="none",
        threshold=0.0,
        diff="",
        commit_sha=None,
        rejection_reason=reason,
        conversation=None,
        extraction_path=extraction_path,
    )


_select_focus = select_focus  # backwards-compatible alias (tests)
