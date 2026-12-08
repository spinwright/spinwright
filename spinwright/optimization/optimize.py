from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from spinwright import platform as platform_mod
from spinwright.config import Config
from spinwright.llm.dispatch import ConversationResult, ToolDefinition, run_conversation
from spinwright.llm.factory import ModelRoles
from spinwright.measurement import callgrind as callgrind_mod
from spinwright.measurement import walltime
from spinwright.measurement.runner import DriverError
from spinwright.measurement.types import CallgrindResult, VerifyResult, WalltimeResult
from spinwright.optimization import review as review_mod
from spinwright.optimization.reference import Reference
from spinwright.profiling import battery as battery_mod
from spinwright.repo import format as format_mod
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
    conversation: ConversationResult | None  # the supervisor's conversation
    extraction_path: Path
    reverted_paths: list[str] = field(default_factory=list)
    # One conversation per delegate_to_worker call, in order.
    worker_conversations: list[ConversationResult] = field(default_factory=list)
    # Supervisor review (a gate for patches that passed the measurement gate,
    # else advisory); set whenever a candidate was measured and
    # verify() passed (accepted or below threshold).
    review: review_mod.PatchReview | None = None
    # Final focus of the attempt (after automatic descent and any supervisor
    # refocus) and the path that led there, e.g. ["to_frame",
    # "_prepare_items (88% of its caller's time)"].
    focus: FocusHint | None = None
    focus_chain: list[str] = field(default_factory=list)
    # Wall-time measurements of the candidate snapshots taken after code-
    # changing delegations (in order; formerly measure_candidate calls).
    candidate_measures: list[dict] = field(default_factory=list)
    # Primary-metric improvement vs the unchanged code (the gate's reference)
    # when earlier accepted patches are stacked below this one; None when
    # this attempt's baseline is the unchanged code (then it equals
    # ``relative_improvement``).
    total_improvement: float | None = None
    reference_label: str | None = None
    # Findings of [pr] lint_command still present in the final candidate
    # (after the worker's lint-fix rounds); None when clean or not configured.
    lint_output: str | None = None
    # Whether the candidate cleared the measurement gate (before the review
    # gate); None when no candidate was measured.
    measurement_passed: bool | None = None


def optimize_once(
    *,
    ws: Workspace,
    extraction_path: Path,
    config: Config,
    models: ModelRoles,
    focus_hint: FocusHint | None = None,
    on_progress: Callable[[str], None] | None = None,
    reference: Reference | None = None,
    explored: Collection[str] = (),
) -> OptimizationResult:
    """Run one optimization attempt against ``extraction_path``.

    ``reference`` is the unchanged code's measurement when earlier accepted
    patches are already applied (see ``optimization.reference``): the patch
    must then beat the unchanged code by the threshold AND improve on this
    attempt's baseline by ``min_step_improvement``. Without it, this
    attempt's baseline is the unchanged code and the threshold applies to it.

    ``explored`` holds the ``file:line:func`` keys of functions earlier loop
    iterations worked on; the focus descent stops before them.

    Workflow:
      1. Measure baseline wallclock + verify.
      2. Drive the supervisor conversation: it analyzes (profile, read source)
         and delegates implementation to the worker via ``delegate_to_worker``
         (each call is a worker conversation that edits and sanity-checks).
      3. Measure candidate wallclock + verify.
      4. If verify passes, the supervisor reviews the patch. For a patch that
         passed the measurement gate the review is part of the gate
         (``measurement.block_not_recommended``); otherwise it's advisory.
      5. If verify passes, the primary metric cleared the gate (threshold,
         and the step when stacked) AND the review isn't ``not_recommended``:
         commit the edits on the working branch. Otherwise revert and report.

    The baseline measurement is always taken before the LLM is invoked so
    the LLM's view of "what counts as improvement" matches the orchestrator's.
    """
    emit = on_progress or (lambda _msg: None)
    # budget.max_attempt_minutes: a hard limit on the supervisor and worker
    # conversations, counted from here; the gate below still runs.
    attempt_minutes = config.budget.max_attempt_minutes
    deadline = time.monotonic() + attempt_minutes * 60 if attempt_minutes > 0 else None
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

    primary_metric = (
        "callgrind_instructions" if baseline_cg is not None else "walltime_median"
    )
    min_step = config.measurement.min_step_improvement
    stacked = reference is not None

    def _total(candidate_wt, candidate_cg) -> float | None:
        """Primary-metric improvement vs the unchanged code (stacked only)."""
        if reference is None:
            return None
        if primary_metric == "callgrind_instructions" and reference.callgrind:
            return _relative_callgrind_improvement(reference.callgrind, candidate_cg)
        return _relative_walltime_improvement(reference.walltime, candidate_wt)

    max_turns = config.budget.max_extraction_turns
    # Snapshot untracked files so new modules the agents create can be told
    # apart from pre-existing ones and included in (or reverted from) the patch.
    new_files = _NewFileTracker(ws.repo_dir)
    worker_kwargs = dict(
        workspace_root=ws.root,
        repo_dir=ws.repo_dir,
        venv_python=venv_python,
        extraction_path=extraction_path,
        profile_default_iterations=config.measurement.walltime_repeats * 200,
        diff_fn=new_files.diff,
    )
    # Profiling is the supervisor's job; the worker implements and checks.
    worker_tools = [
        t
        for t in registry.build_worker_tools(**worker_kwargs)
        if t.name != "profile_cprofile"
    ]
    worker_conversations: list[ConversationResult] = []
    # Labels of the focus path: the orchestrator's pick, any automatic
    # descent, and any supervisor refocus (the last entry is the final focus).
    focus_chain: list[str] = []
    # Source of the current focus (from the focus battery), passed to each
    # worker delegation so the worker doesn't have to read it again.
    focus_source: tuple[str, str] | None = None  # (location, source)
    max_delegations = config.budget.max_worker_delegations
    max_worker_turns = config.budget.max_worker_turns

    # The analysis battery (profiling.battery) runs whenever the focus is
    # assigned and whenever new code is tested, so the supervisor always gets
    # the same picture without spending tool rounds on it. The first one
    # (descent from the picked focus, or run() itself when there is none)
    # is also the baseline for the hot-function comparisons.
    emit("analysis battery: focus (descent, call tree, line + sampling profiles)…")
    baseline_snapshot = battery_mod.snapshot(
        venv_python,
        extraction_path,
        battery_mod.location(focus_hint) if focus_hint is not None else "",
        cwd=ws.repo_dir,
        descend=focus_hint is not None,
        avoid=set(explored),
    )
    focus_brief = None
    if baseline_snapshot.error:
        emit("focus analysis unavailable; continuing without the brief")
    elif focus_hint is not None and baseline_snapshot.focus is not None:
        focus_brief = battery_mod.format_focus(baseline_snapshot)
        focus_chain.extend(baseline_snapshot.chain)
        if len(baseline_snapshot.chain) > 1:
            emit("focus descended: " + " → ".join(baseline_snapshot.chain))
        focus_hint = baseline_snapshot.focus
        if baseline_snapshot.source:
            focus_source = (baseline_snapshot.source_location, baseline_snapshot.source)

    candidate_measures: list[dict] = []
    last_snapshot_diff: str | None = None
    format_command = config.pr.format_command.strip()
    repo_root = ws.repo_dir.resolve()

    def _format_candidate() -> list[str]:
        """Format the uncommitted candidate with the repo's tooling
        ([pr] format_command) so what gets measured, verified and reviewed is
        the code that will be committed. (Formatting only after acceptance
        once shipped a lint autofix, `if len(a):` → `if a:`, that raised on
        a NumPy array.) Returns the formatted paths."""
        current = new_files.diff()
        if not format_command or not current.strip():
            return []
        fmt = format_mod.format_working_tree(
            ws,
            format_command,
            [str(p.relative_to(repo_root)) for p in _diff_paths(ws.repo_dir, current)],
        )
        if fmt.error:
            emit(f"formatting skipped: {fmt.error.splitlines()[0]}")
        elif fmt.formatted_paths:
            emit(f"formatted {', '.join(fmt.formatted_paths)}")
        return fmt.formatted_paths

    lint_command = config.pr.lint_command.strip()

    def _changed_paths() -> list[str]:
        return [
            str(p.relative_to(repo_root))
            for p in _diff_paths(ws.repo_dir, new_files.diff())
        ]

    def _lint_candidate() -> format_mod.LintResult | None:
        """Run [pr] lint_command on the candidate's changed files (check
        only). None when not configured, nothing changed, or it can't run."""
        if not lint_command:
            return None
        paths = _changed_paths()
        if not paths:
            return None
        lr = format_mod.run_lint(ws, lint_command, paths)
        if lr.error:
            emit(f"lint skipped: {lr.error.splitlines()[0]}")
            return None
        return lr

    def _snapshot_callgrind() -> CallgrindResult | None:
        """A quick Callgrind count of the current tree (small autoscale
        target), when Callgrind is the gate's metric; None if off or failed."""
        min_inst = config.measurement.snapshot_callgrind_min_instructions
        if primary_metric != "callgrind_instructions" or min_inst <= 0:
            return None
        emit("  candidate Callgrind count…")
        try:
            cg, cg_vr = callgrind_mod.measure_callgrind(
                venv_python,
                extraction_path,
                valgrind_path=config.measurement.callgrind_path,
                autoscale_min_instructions=min_inst,
                cwd=ws.repo_dir,
                timeout_seconds=600.0,
            )
        except Exception as e:  # unavailable, timeout, driver crash
            emit(f"  candidate Callgrind skipped: {str(e).splitlines()[0]}")
            return None
        if not cg_vr.passed or cg.instructions <= 0:
            return None
        return cg

    def _candidate_snapshot() -> dict:
        """Measure the current tree (the gate's wall-time measurement) and run
        the battery on it; the result goes back with the delegation."""
        emit(
            f"analysis battery: candidate #{len(candidate_measures) + 1} "
            "(measure, call tree, line + sampling profiles)…"
        )
        formatted = _format_candidate()
        try:
            wt, vr = walltime.measure(
                venv_python, extraction_path, repeats=repeats, cwd=ws.repo_dir
            )
        except DriverError as e:
            result = {
                "error": "the harness crashed with the current changes: "
                + (e.stderr or e.stdout or "")[-800:]
            }
            candidate_measures.append(result)
            return result
        rel = _relative_walltime_improvement(baseline_wt, wt)
        cg = _snapshot_callgrind() if vr.passed else None
        cg_rel = _relative_callgrind_improvement(baseline_cg, cg)
        # "improvement" is in the gate's metric when it could be measured.
        gate_rel = cg_rel if cg_rel is not None else rel
        result = {
            "metric": _metric_label(
                "callgrind_instructions" if cg_rel is not None else "walltime_median"
            ),
            "improvement": f"{gate_rel:+.1%}" if gate_rel is not None else None,
            "threshold": f"{threshold:.0%}",
            "baseline_median_us": round(baseline_wt.median_seconds * 1e6, 2),
            "candidate_median_us": round(wt.median_seconds * 1e6, 2),
            "verify_passed": vr.passed,
            "peak_memory_bytes": {
                "baseline": baseline_wt.peak_memory_bytes,
                "candidate": wt.peak_memory_bytes,
            },
        }
        if cg_rel is not None:
            result["wall_time_improvement"] = f"{rel:+.1%}" if rel is not None else None
            result["callgrind_instructions"] = {
                "baseline": baseline_cg.instructions,
                "candidate": cg.instructions,
            }
        if stacked:
            total = (
                _total(wt, cg)
                if cg_rel is not None
                else _relative_walltime_improvement(reference.walltime, wt)
            )
            result["vs_unchanged_code"] = {
                "improvement": f"{total:+.1%}" if total is not None else None,
                "threshold": f"{threshold:.0%}",
            }
            result["min_step"] = f"{min_step:.0%} (the 'improvement' above)"
        if not vr.passed:
            result["verify_error"] = (vr.error or "")[-800:]
        if primary_metric == "callgrind_instructions" and cg_rel is None:
            result["note"] = (
                "The gate uses Callgrind instructions, which this wall-time "
                "measurement doesn't include. They can differ by several "
                "points, so don't stop on a candidate that only just clears "
                "the threshold in wall time."
            )
        lr = _lint_candidate()
        if lr is not None and not lr.ok:
            result["lint"] = (
                f"`{lint_command}` reports (fix with a delegation; any left "
                "at the end go to the worker automatically):\n" + lr.output
            )
        if formatted:
            result["formatted"] = (
                f"{', '.join(formatted)} reformatted with `{format_command}` "
                "before measuring (see `git_diff`); fix any behavior change "
                "it caused."
            )
        candidate_measures.append(dict(result))
        if vr.passed:
            target = ""
            if focus_hint is not None:
                # By name when known: edits can shift the focus's line number.
                target = focus_hint.qualname or battery_mod.location(focus_hint)
            snap = battery_mod.snapshot(
                venv_python, extraction_path, target, cwd=ws.repo_dir, descend=False
            )
            if snap.error and target:  # e.g. the focus function was removed
                snap = battery_mod.snapshot(
                    venv_python, extraction_path, "", cwd=ws.repo_dir, descend=False
                )
            if not snap.error:
                changes = battery_mod.format_changes(
                    baseline_snapshot.stats, snap.stats
                )
                sections = [changes] if changes else []
                sections += battery_mod.profile_sections(
                    snap,
                    label=snap.focus.funcname if snap.focus else "run",
                    source=False,
                )
                result["profile"] = _truncate(
                    "\n\n".join(sections), _MAX_CANDIDATE_PROFILE_CHARS
                )
        return result

    def _delegate(args: dict) -> dict:
        """``delegate_to_worker`` handler: run one worker conversation, then
        (if it changed the tree) a candidate snapshot."""
        nonlocal last_snapshot_diff
        n = len(worker_conversations)
        if n >= max_delegations:
            return {
                "error": f"delegation limit reached ({max_delegations}); "
                "inspect the diff and end your turn."
            }
        emit(f"supervisor → worker (delegation {n + 1}/{max_delegations})")
        conv = run_conversation(
            models.worker.provider,
            model=models.worker.model_id,
            system=_build_worker_system_prompt(
                tools=worker_tools, max_worker_turns=max_worker_turns
            ),
            initial_user_message=_build_worker_message(
                extraction_path=extraction_path,
                focus_hint=focus_hint,
                task=args["task"],
                focus_source=focus_source,
                source_may_be_stale=n > 0,
            ),
            tools=worker_tools,
            max_turns=max_worker_turns,
            on_progress=lambda msg: emit(f"  worker: {msg}"),
            deadline=deadline,
        )
        worker_conversations.append(conv)
        current_diff = new_files.diff()
        result = {
            "worker_summary": conv.final_text,
            "stop_reason": conv.stop_reason,
            "rounds_used": _model_rounds(conv),
            "round_limit": max_worker_turns,
            "diff": _truncate(current_diff, _MAX_DELEGATION_DIFF_CHARS),
            "delegations_remaining": max_delegations - len(worker_conversations),
        }
        if conv.stop_reason == "max_turns":
            result["warning"] = (
                "The worker hit its round limit before finishing; the diff may "
                "be incomplete or unchecked. Narrow the task if you delegate again."
            )
        if deadline is not None and time.monotonic() >= deadline:
            # The supervisor's next request ends the conversation anyway;
            # skip the snapshot (a minute or more of measuring).
            result["time_up"] = (
                "The attempt's time limit has passed: the orchestrator now "
                "measures and gates the current tree."
            )
            return result
        if current_diff.strip() and current_diff != last_snapshot_diff:
            result["candidate"] = _candidate_snapshot()
            # The formatter may have changed the tree; compare against that.
            last_snapshot_diff = new_files.diff()
        if result["delegations_remaining"] == 0:
            # Seen live: with nothing left to try, the supervisor kept
            # reading source for several rounds (each re-sending a 40k+
            # context) without changing the outcome.
            result["next_step"] = (
                "That was your last delegation. End your turn now with your "
                "final summary (the orchestrator measures and gates the "
                "current tree). Don't read more source or profile."
            )
        return result

    def _refocus(args: dict) -> dict:
        """``refocus`` handler: the focus battery for a new target, which
        becomes the attempt's focus (for the worker's tasks and the record)."""
        nonlocal focus_hint, focus_source
        target = args["qualname"]
        emit(f"supervisor refocusing on {target}… (analysis battery)")
        snap = battery_mod.snapshot(
            venv_python, extraction_path, target, cwd=ws.repo_dir, descend=False
        )
        if snap.error or snap.focus is None:
            return {"error": f"could not analyze {target!r} (not called by run()?)"}
        focus_hint = snap.focus
        focus_source = (snap.source_location, snap.source) if snap.source else None
        focus_chain.append(f"{snap.chain[0]} (refocus)")
        return {
            "focus": snap.focus.qualname or snap.focus.funcname,
            "analysis": battery_mod.format_focus(snap),
        }

    supervisor_tools = registry.build_supervisor_tools(
        delegate=_delegate,
        refocus=_refocus,
        **worker_kwargs,
    )
    system_prompt = _build_system_prompt(
        threshold=threshold,
        primary_metric=primary_metric,
        focus_hint=focus_hint,
        tools=supervisor_tools,
        max_delegations=max_delegations,
        max_worker_turns=max_worker_turns,
        stacked_min_step=min_step if stacked else None,
    )
    user_message = _build_user_message(
        extraction_path=extraction_path,
        baseline_wt=baseline_wt,
        baseline_cg=baseline_cg,
        callgrind_disabled_reason=callgrind_disabled_reason,
        focus_hint=focus_hint,
        focus_brief=focus_brief,
    )
    nudged = False

    def _delegate_nudge() -> str | None:
        # Once, at half the attempt's time, if nothing was delegated yet.
        # Seen live: glm-5.4 read and reasoned for the whole 30-minute
        # attempt and ended without delegating.
        nonlocal nudged
        if nudged or deadline is None or worker_conversations:
            return None
        if time.monotonic() < deadline - attempt_minutes * 60 / 2:
            return None
        nudged = True
        return _SUPERVISOR_DELEGATE_NUDGE

    emit(
        f"running supervisor {models.supervisor.spec} with worker "
        f"{models.worker.spec} (up to {max_turns} turns each, "
        f"{max_delegations} delegations)…"
    )
    conversation = run_conversation(
        models.supervisor.provider,
        model=models.supervisor.model_id,
        system=system_prompt,
        initial_user_message=user_message,
        tools=supervisor_tools,
        max_turns=max_turns,
        on_progress=lambda msg: emit(f"supervisor: {msg}"),
        deadline=deadline,
        wrap_up_note=_SUPERVISOR_WRAP_UP,
        wrap_up_seconds=300,
        tool_result_note=_delegate_nudge,
    )
    emit(
        f"supervisor finished: {conversation.stop_reason} "
        f"after {len(conversation.turns)} turns, "
        f"{len(worker_conversations)} delegation(s)"
    )

    # Format the final candidate too (edits after the last snapshot). Then
    # lint it; remaining findings go to the worker (budget.max_lint_rounds),
    # whose fix is formatted again. The measurement below judges this code.
    _format_candidate()
    lint_left: str | None = None
    lr = _lint_candidate()
    lint_rounds = 0
    while lr is not None and not lr.ok:
        if lint_rounds >= config.budget.max_lint_rounds:
            lint_left = lr.output
            emit("lint findings remain after the lint-fix round(s)")
            break
        lint_rounds += 1
        emit(f"worker fixing lint findings (round {lint_rounds})…")
        worker_conversations.append(
            run_conversation(
                models.worker.provider,
                model=models.worker.model_id,
                system=_build_worker_system_prompt(
                    tools=worker_tools, max_worker_turns=max_worker_turns
                ),
                initial_user_message=_build_worker_message(
                    extraction_path=extraction_path,
                    focus_hint=focus_hint,
                    task=format_mod.lint_fix_task(lr.output, _changed_paths()),
                    focus_source=None,
                    source_may_be_stale=True,
                ),
                tools=worker_tools,
                max_turns=max_worker_turns,
                on_progress=lambda msg: emit(f"  worker: {msg}"),
            )
        )
        _format_candidate()
        lr = _lint_candidate()
    diff = new_files.diff()
    new_paths = new_files.all_seen()

    block_on_review = config.measurement.block_not_recommended

    def _review(*, accepted: bool) -> review_mod.PatchReview:
        # The review gates only patches that passed the measurement gate.
        gating = accepted and block_on_review
        emit(
            "supervisor reviewing the patch "
            f"({'part of the gate' if gating else 'advisory'})…"
        )
        rv = review_mod.review_patch(
            models=models,
            diff=diff,
            baseline_wt=baseline_wt,
            candidate_wt=candidate_wt,
            baseline_cg=baseline_cg,
            candidate_cg=candidate_cg,
            gate_metric=primary_metric,
            threshold=threshold,
            accepted=accepted,
            gating=gating,
            focus_label=(focus_hint.qualname or focus_hint.funcname)
            if focus_hint
            else None,
            agent_summary=conversation.final_text,
            venv_python=venv_python,
            max_turns=config.budget.max_review_turns,
            max_minutes=config.budget.max_review_minutes,
            on_progress=lambda msg: emit(f"reviewer: {msg}"),
        )
        emit(f"review verdict: {rv.verdict}")
        return rv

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
            worker_conversations=worker_conversations,
            focus=focus_hint,
            focus_chain=focus_chain,
            candidate_measures=candidate_measures,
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
            worker_conversations=worker_conversations,
            focus=focus_hint,
            focus_chain=focus_chain,
            candidate_measures=candidate_measures,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
        )
    rel_wt = _relative_walltime_improvement(baseline_wt, candidate_wt)
    rel_cg = _relative_callgrind_improvement(baseline_cg, candidate_cg)
    rel_primary = rel_cg if primary_metric == "callgrind_instructions" else rel_wt
    gate_metric = primary_metric
    total_primary = _total(candidate_wt, candidate_cg)
    ref_label = reference.label if reference is not None else None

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
            worker_conversations=worker_conversations,
            focus=focus_hint,
            focus_chain=focus_chain,
            candidate_measures=candidate_measures,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
            total_improvement=total_primary,
            reference_label=ref_label,
            lint_output=lint_left,
        )

    reason = _gate_rejection(
        rel_primary,
        total_primary if stacked else rel_primary,
        threshold=threshold,
        min_step=min_step if stacked else None,
        label=_metric_label(gate_metric),
    )
    # Review before reverting so read_source sees the patched code. A
    # `not_recommended` verdict rejects a patch that passed the measurement
    # gate (measurement.block_not_recommended): verify() only covers the
    # harness's data, and the review can catch behavior changes it misses.
    measurement_passed = reason is None
    patch_review = _review(accepted=measurement_passed)
    if reason is None and block_on_review and patch_review.verdict == "not_recommended":
        reason = _review_rejection(patch_review)
    if reason is not None:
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
            rejection_reason=reason,
            conversation=conversation,
            worker_conversations=worker_conversations,
            focus=focus_hint,
            focus_chain=focus_chain,
            candidate_measures=candidate_measures,
            extraction_path=extraction_path,
            reverted_paths=revert.reverted_paths,
            review=patch_review,
            measurement_passed=measurement_passed,
            total_improvement=total_primary,
            reference_label=ref_label,
            lint_output=lint_left,
        )

    # Accept: commit the changed files.
    changed_paths = _diff_paths(ws.repo_dir, diff)
    stack_note = (
        f"; -{total_primary:.0%} vs unchanged code" if total_primary is not None else ""
    )
    commit_msg = (
        f"spinwright: optimize {extraction_path.name} "
        f"(-{rel_primary:.0%} {_metric_label(gate_metric)}{stack_note})"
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
        worker_conversations=worker_conversations,
        focus=focus_hint,
        focus_chain=focus_chain,
        candidate_measures=candidate_measures,
        extraction_path=extraction_path,
        review=patch_review,
        measurement_passed=True,
        total_improvement=total_primary,
        reference_label=ref_label,
        lint_output=lint_left,
    )


def _review_rejection(review: review_mod.PatchReview) -> str:
    """Rejection reason for a patch the review blocked (first line kept
    short: reports show only the first line)."""
    summary = " ".join(review.summary.split())
    first = summary.split(". ")[0][:300] if summary else ""
    return "supervisor review: not_recommended" + (f" — {first}" if first else "")


def _gate_rejection(
    step: float | None,
    total: float | None,
    *,
    threshold: float,
    min_step: float | None,
    label: str,
) -> str | None:
    """Why the gate rejects a verified candidate, or None to accept.

    ``step`` is the improvement over this attempt's baseline; ``total`` over
    the unchanged code (equal to ``step`` when nothing is stacked below).
    ``min_step`` is set only when earlier accepted patches are stacked."""
    if step is None or total is None:
        return "could not compute improvement"
    if min_step is None:
        if step < threshold:
            return f"{label} improvement {step:.2%} is below threshold {threshold:.0%}"
        return None
    if total < threshold:
        return (
            f"{label} improvement vs the unchanged code {total:.2%} is below "
            f"threshold {threshold:.0%} (this patch's step: {step:+.2%})"
        )
    if step < min_step:
        return (
            f"this patch's own {label} improvement {step:.2%} is below the "
            f"minimum step {min_step:.0%} (vs the unchanged code: {total:.2%})"
        )
    return None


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


# Cap on the diff returned to the supervisor after each delegation.
_MAX_DELEGATION_DIFF_CHARS = 20_000
_MAX_CANDIDATE_PROFILE_CHARS = 7_000


def _model_rounds(conv: ConversationResult) -> int:
    """Number of model responses (assistant turns) in a conversation."""
    return sum(1 for t in conv.turns if t.role == "assistant")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (truncated; {len(text):,} chars total)"


class _NewFileTracker:
    """Tracks source files created during one attempt.

    ``git_diff`` marks new files intent-to-add, after which git no longer
    lists them as untracked; so every new path ever seen is remembered.
    ``diff()`` covers the ones still on disk (dropping index entries for any
    the agents deleted again); ``all_seen()`` is what a revert must remove.
    """

    def __init__(self, repo_dir: Path) -> None:
        self._repo_dir = repo_dir
        self._before = git.git_untracked(repo_dir)
        self._seen: set[str] = set()

    def _refresh(self) -> list[str]:
        self._seen |= git.git_untracked(self._repo_dir) - self._before
        gone = [p for p in self._seen if not (self._repo_dir / p).exists()]
        if gone:
            git.git_forget_new(self._repo_dir, gone)
        return sorted(p for p in self._seen if (self._repo_dir / p).exists())

    def diff(self) -> str:
        return git.git_diff(self._repo_dir, self._refresh())

    def all_seen(self) -> list[str]:
        self._refresh()
        return sorted(self._seen)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


_SUPERVISOR_DELEGATE_NUDGE = (
    "Half of this attempt's time is gone and nothing has been delegated yet. "
    "Stop reading: decide on the optimization from what you have and call "
    "`delegate_to_worker` now. The candidate snapshot it returns will tell "
    "you more than further reading."
)


_SUPERVISOR_WRAP_UP = (
    "This attempt has about 5 minutes left. Don't start new work: end your "
    "turn now with your final summary (the orchestrator measures and gates "
    "the current tree), or delegate one small fix or a revert if the tree is "
    "broken."
)


_SYSTEM_PROMPT_TEMPLATE = """\
You are Spinwright's optimization supervisor. You have ONE attempt at a patch
that makes the extraction's `run()` faster, with the verify() check still
passing. While the code in `run()` is used for measurement, consider
performance enhancements in the broader context of different scales of inputs
and how the routine is used, i.e., do not narrowly enhance just for the specific
configuration of `run()`.

The orchestrator measures `run(state)` before and after the patch. The
primary metric on this run is {primary_metric_label}; to be accepted, the
patch must reduce it by at least {threshold:.0%} without breaking verify().
({callgrind_note}) A senior reviewer will also judge the patch's trade-offs
(gain vs. added complexity and memory), so prefer clear, maintainable changes.

You analyze; a worker model implements. You cannot edit files or run code
yourself. Use `delegate_to_worker` (at most {max_delegations} times; each
worker gets at most {max_worker_turns} model rounds). Each call returns the
worker's summary and the resulting diff; inspect it.

Make the FIRST delegation complete, so it is usually the only one:
- Name the exact file(s) and function(s) to change.
- Specify the new algorithm or code concretely (sketch the code if it helps),
  not just the goal.
- List the edge cases the change must preserve (dtypes, empty inputs,
  ordering, mutation, error behavior) and any fallback that's required for
  correctness.
- Tell the worker to run `sanity_check` once after editing, and not to time
  or benchmark anything: the orchestrator measures performance.
Use further delegations only to fix a specific problem you see in the
returned diff (or to revert), with equally concrete instructions.

Analysis comes to you automatically: the orchestrator runs a fixed battery
(call tree, hottest lines, sampling profile) so you don't need tool calls
for it.
- The first message has the focus battery. If one in-repo callee dominated
  the profiled function, the focus was already moved down to it (the descent
  chain is shown). It includes the deep call tree below the final focus
  (time per call edge and self time), the focus's hottest lines and source,
  and a sampling profile of run() that charges C/NumPy time to the calling
  line. Check the tree for hot spots deeper than the focus.
- `refocus` moves the focus, e.g. up the chain to a caller where a batched
  or cached fix belongs, or to a different hot function, and returns the
  same battery for it.
- Every delegation that changes code returns a `candidate` snapshot: the
  orchestrator's own measurement of the current tree against this attempt's
  baseline (`improvement` in the gate's metric, named under `metric`: a quick
  Callgrind count when the gate uses Callgrind, otherwise median wall time;
  vs the {threshold:.0%} threshold; plus verify() and peak memory), the hot
  functions whose time moved most, and the call tree, hottest lines and
  sampling profile on the new code. Decide from it; never use the profilers
  to estimate a patch's gain. The final gate re-measures, so a candidate
  within a couple of points of the threshold may still miss it: if
  delegations remain, push it further. If the repo's formatter is
  configured, the candidate is formatted first (noted under `formatted`);
  lint autofixes can change behavior, so a failed verify() right after
  formatting may need a small fix delegation.
- The profiling tools (`profile_lines`, `call_graph`, `profile_sampling`,
  `profile_cprofile`) are only for detail the battery lacks, e.g. the lines
  of a function other than the focus, or the whole run's tree
  (`call_graph` with no qualname).
Keep tool calls few, since each round re-sends the whole conversation. Once
a candidate clears the threshold, or further work is unlikely to, end your
turn promptly with your final summary instead of reading more code.

Tools available (each tool's full JSON Schema is sent alongside this prompt):
{tools_section}

Rules for the patch:
- Pure-Python edits only. No new C extensions, no Cython, no Rust. Swapping
  a pure-Python implementation for an already-available stdlib or NumPy
  equivalent IS allowed.
- Do not modify the test's public API or the extraction's `setup` / `run` /
  `verify` signatures.
- Do not weaken or change `verify()`. If the edit makes verify fail, you
  need a different edit, not a different verify.
- Don't cache results across calls: no memoizing on objects, `id()` or
  global dicts, and no caches on mutable containers. The harness calls
  `run()` repeatedly on the same inputs, so a cross-call cache only inflates
  the measurement; it also risks stale results and unbounded memory, and the
  reviewer rejects it. Make the computation itself cheaper. (Precomputing
  once inside a single call is fine.)
- Keep the patch minimal for the gain. Prefer public or local data access
  over reaching into other objects' private attributes, and avoid adding a
  second code path unless a fallback is needed for correctness. The reviewer
  will weigh these costs against the speedup.
- One round: end the turn once the worker's diff is the patch you want, OR
  after deciding no improvement is available (then say so explicitly, and
  have the worker revert all changes first if it made any).

End the turn with a brief one-sentence summary of the change and why.
"""


_WORKER_SYSTEM_PROMPT_TEMPLATE = """\
You are Spinwright's optimization worker. A supervisor has analyzed a
performance problem and gives you a concrete task. Carry it out precisely,
then end your turn with a short summary of exactly what you changed (files,
functions) and the result of your sanity check. If the task can't be done as
specified, say why instead of improvising a different change.

You have at most {max_worker_turns} model rounds, so work efficiently: read
only the source you need, make the edit, check it, and stop.

Tools available (each tool's full JSON Schema is sent alongside this prompt):
{tools_section}

Rules:
- Pure-Python edits only. No new C extensions, no Cython, no Rust.
- Do not modify the extraction harness or the test's public API.
- Do not weaken or change `verify()`.
- Don't add caches that persist across calls (on objects, `id()` or global
  dicts), even if asked to speed up repeated calls.
- Do NOT time, benchmark, or profile your change, and do not try alternative
  variants to compare speed. The orchestrator measures performance after you
  finish; your job is a correct implementation of the task.
- After editing, call `sanity_check` once. If it fails, fix the problem and
  call it again; if you can't fix it, revert your change (git_revert_path or
  git_revert_all) before ending the turn.
- Use `run_python` only to check a specific behavior you're unsure about
  (e.g. an edge case named in the task), not for timing.
- Read only what you need to make the edit: the focus function's source is
  in the task message when available. Use `read_source` for a specific
  function or method (not a whole class or module), and `read_lines` for a
  range of a large file. Everything you read is re-sent on every later round.
"""


def _build_worker_system_prompt(
    *, tools: list[ToolDefinition], max_worker_turns: int = 20
) -> str:
    return _WORKER_SYSTEM_PROMPT_TEMPLATE.format(
        tools_section=_format_tools_section(tools),
        max_worker_turns=max_worker_turns,
    )


def _build_worker_message(
    *,
    extraction_path: Path,
    focus_hint: FocusHint | None,
    task: str,
    focus_source: tuple[str, str] | None = None,
    source_may_be_stale: bool = False,
) -> str:
    lines = [f"Extraction harness (measured by the orchestrator): `{extraction_path}`"]
    if focus_hint is not None:
        label = focus_hint.qualname or focus_hint.funcname
        lines.append(
            f"Profiled focus: `{label}` ({focus_hint.filename}:{focus_hint.lineno})"
        )
    if focus_source is not None:
        loc, src = focus_source
        note = (
            "as of the start of this attempt. Earlier delegations may have "
            "edited it, so check git_diff (or re-read it) before editing"
            if source_may_be_stale
            else "no need to read_source it again"
        )
        lines += [
            "",
            f"Source of the focus function ({loc}); {note}:",
            "```python",
            src.rstrip(),
            "```",
        ]
    lines += ["", "Task from the supervisor:", task]
    return "\n".join(lines)


def _build_system_prompt(
    *,
    threshold: float,
    primary_metric: str,
    focus_hint: FocusHint | None,
    tools: list[ToolDefinition],
    max_delegations: int = 4,
    max_worker_turns: int = 20,
    stacked_min_step: float | None = None,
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
        max_delegations=max_delegations,
        max_worker_turns=max_worker_turns,
    )
    if stacked_min_step is not None:
        base += (
            "\n\nEarlier accepted patches are already applied. The threshold "
            f"applies to the unchanged code (before any spinwright patch): the "
            f"patched code must be at least {threshold:.0%} better than it, AND "
            f"this patch must improve on the current state by at least "
            f"{stacked_min_step:.0%}. Complementary patches that build on the "
            "earlier ones are welcome."
        )
    if focus_hint is not None:
        base += (
            "\n\nThe orchestrator picked a starting focus for you based on "
            "the current profile (see the user message). Spend the attempt "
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
    focus_brief: str | None = None,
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
    if focus_brief:
        lines.extend(
            ["", "Analysis of the focus (orchestrator-computed):", focus_brief]
        )
    lines.extend(
        [
            "",
            "Start from the focus analysis above (if any) and read the focus "
            "function's source; use the profiling tools only for detail you "
            "still need. "
            "Decide on ONE optimization, delegate its implementation to the "
            "worker, check the returned diff, and end the turn.",
        ]
    )
    return "\n".join(lines)
