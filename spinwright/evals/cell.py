"""Run one eval cell: one suite case × one (supervisor, worker) pair × one
repeat, scored by the fixed judge model.

Steps: prepare a workspace at the suite's commit (or reset a given one),
install the case's frozen harness, run the optimization loop exactly as
``spinwright run`` does (no PR), run the regression check on accepted
patches, re-review every measured patch with the judge, and write
``cell.json`` (the summary the report reads), ``diff.patch`` and the full
``run/run_summary.json``.

Any failure (provider errors, Ollama context-length errors, timeouts, a
crashed harness) becomes ``status = "error"`` with an ``error_kind``; the
cell itself never raises, so one bad model can't sink a matrix.
"""

from __future__ import annotations

import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import spinwright
from spinwright import run_log
from spinwright.llm import factory as factory_mod
from spinwright.llm.factory import ModelRoles
from spinwright.optimization import loop as loop_mod
from spinwright.optimization import regression as regression_mod
from spinwright.optimization import review as review_mod
from spinwright.repo import venv as venv_mod
from spinwright.repo import workspace as workspace_mod
from spinwright.repo.workspace import Workspace

from .suite import Case, Cell, Suite

if TYPE_CHECKING:
    from spinwright.llm.dispatch import ConversationResult
    from spinwright.llm.providers.base import Provider
    from spinwright.optimization.optimize import OptimizationResult

CELL_FILE = "cell.json"
SCHEMA_VERSION = 1


@dataclass
class CellOutcome:
    path: Path
    data: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.data.get("status", "error")


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

_ERROR_PATTERNS = (
    (
        "context_length",
        r"context[ _-]?(length|window)|maximum context|too many tokens|"
        r"prompt is too long|context.*exceed|exceeds? .*context",
    ),
    ("rate_limit", r"\b429\b|rate[ _-]?limit|too many requests|overloaded"),
    ("auth", r"\b401\b|\b403\b|unauthori[sz]ed|invalid api key|missing.*api[ _]key"),
    ("model_not_found", r"model .*not found|\b404\b|unknown model|no such model"),
    ("timeout", r"timed? ?out|timeout"),
    ("provider", r"\b5\d\d\b|bad gateway|service unavailable|internal server error"),
)


def classify_error(message: str) -> str:
    """A coarse kind for an error message, for the report's error table."""
    low = message.lower()
    for kind, pattern in _ERROR_PATTERNS:
        if re.search(pattern, low):
            return kind
    return "other"


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}"
        )
    return proc.stdout.strip()


def prepare_workspace(
    suite: Suite,
    root: Path | None,
    *,
    branch: str,
    emit: Callable[[str], None],
    commit: str = "",
) -> Workspace:
    """A workspace whose repo is at ``commit`` (default: ``suite.commit``; a
    case's own commit in an accumulating suite) on a fresh ``branch``.

    ``root`` that already holds a prepped workspace (``spinwright prep``) is
    reused: the repo is force-reset to that commit (tracked changes and
    untracked files are discarded; ignored files such as build artifacts of
    the editable install are kept). Otherwise a new workspace is cloned and
    its venv built, at ``root`` or a temporary directory."""
    commit = commit or suite.commit
    if root is not None and (root / "repo" / ".git").exists():
        ws = workspace_mod.reuse(root)
        emit(f"resetting workspace {root} to {commit[:12]}")
        repo = ws.repo_dir
        if _git(repo, "cat-file", "-t", commit) != "commit":
            _git(repo, "fetch", "origin", commit)
        _git(repo, "checkout", "-f", "-B", branch, commit)
        _git(repo, "clean", "-fd")
        return Workspace(
            root=ws.root,
            repo_dir=repo,
            venv_dir=ws.venv_dir,
            branch=branch,
            base_sha=commit,
            keep=True,
        )
    emit(f"cloning {suite.repo} at {commit[:12]}")
    ws = workspace_mod.create(
        source=suite.repo,
        ref=commit,
        branch_prefix="",
        branch_suffix=branch,
        keep=True,
        root=root,
    )
    emit("creating venv + installing target")
    venv_mod.create(ws)
    venv_mod.install_target(
        ws, extras=suite.extras, requirements_files=suite.requirements
    )
    return ws


def install_harness(
    ws: Workspace, suite: Suite, case: Case, corpus_dir: str
) -> tuple[Workspace, Path]:
    """Copy the case's frozen harness (and NOTES) into the corpus dir and
    commit it as spinwright, so the gate's unchanged code is the suite
    commit. Returns the workspace with ``base_sha`` at that commit."""
    src = case.harness_path(suite.dir)
    dest_dir = ws.repo_dir / corpus_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    init_py = dest_dir / "__init__.py"
    if not init_py.exists():
        init_py.write_text("")
    paths.append(init_py)
    dest = dest_dir / src.name
    shutil.copyfile(src, dest)
    paths.append(dest)
    notes = case.notes_path(suite.dir)
    if notes.exists():
        shutil.copyfile(notes, dest_dir / notes.name)
        paths.append(dest_dir / notes.name)
    rels = [str(p.relative_to(ws.repo_dir)) for p in paths]
    if _git(ws.repo_dir, "status", "--porcelain", "--", *rels):
        sha = workspace_mod.commit(
            ws, paths, message=f"spinwright: eval harness {suite.name}/{case.id}"
        )
    else:  # the case commit already carries this exact harness
        sha = _git(ws.repo_dir, "rev-parse", "HEAD")
    return (
        Workspace(
            root=ws.root,
            repo_dir=ws.repo_dir,
            venv_dir=ws.venv_dir,
            branch=ws.branch,
            base_sha=sha,
            keep=ws.keep,
        ),
        dest,
    )


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------


def _tokens(convs: list[ConversationResult | None]) -> dict:
    out = {"input": 0, "output": 0, "cache_read": 0, "cache_create": 0}
    for c in convs:
        if c is None:
            continue
        out["input"] += c.input_tokens
        out["output"] += c.output_tokens
        out["cache_read"] += c.cache_read_input_tokens
        out["cache_create"] += c.cache_creation_input_tokens
    return out


def _rounds(conv: ConversationResult | None) -> int:
    if conv is None:
        return 0
    return sum(1 for t in conv.turns if t.role == "assistant")


def _pct(x: float | None) -> float | None:
    return None if x is None else round(100.0 * x, 2)


def _iteration_summary(it: OptimizationResult, judge: dict | None) -> dict:
    conv = it.conversation
    tools = Counter(tc.get("name", "?") for tc in (conv.tool_calls if conv else []))
    return {
        "accepted": it.accepted,
        "gate_metric": it.gate_metric,
        "improvement_pct": _pct(it.relative_improvement),
        "callgrind_pct": _pct(it.relative_callgrind_improvement),
        "walltime_pct": _pct(it.relative_walltime_improvement),
        "total_vs_unchanged_pct": _pct(it.total_improvement),
        "rejection_reason": it.rejection_reason,
        "focus": (it.focus.qualname or it.focus.funcname) if it.focus else None,
        "pair_review": it.review.verdict if it.review else None,
        "judge": judge,
        "has_diff": bool(it.diff.strip()),
        "peak_memory_bytes": {
            "baseline": it.baseline_walltime.peak_memory_bytes
            if it.baseline_walltime
            else None,
            "candidate": it.candidate_walltime.peak_memory_bytes
            if it.candidate_walltime
            else None,
        },
        "supervisor_rounds": _rounds(conv),
        "supervisor_stop": conv.stop_reason if conv else None,
        "tool_calls": dict(tools),
        "delegations": len(it.worker_conversations),
        "worker_rounds": [_rounds(w) for w in it.worker_conversations],
        "candidate_snapshots": len(it.candidate_measures),
        "lint_left": bool(it.lint_output),
    }


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


def _outcome_note(it: OptimizationResult, *, applied: bool) -> str:
    """What happened to the patch, for the judge: the measurement gate is
    reported separately in the message; this adds the review gate's part
    and whether ``read_source`` shows the patched code."""
    parts = []
    rv = it.review
    if it.accepted:
        parts.append("Outcome: accepted (committed).")
    elif it.measurement_passed and rv is not None and rv.verdict == "not_recommended":
        parts.append(
            "Outcome: it passed the measurement gate but the optimizing "
            "pair's own reviewer rejected it as `not_recommended`. Its "
            "reasoning is below; it may be right or wrong, so check its "
            "claims against the code yourself and give your own verdict."
        )
        for label, text in (
            ("summary", rv.summary),
            ("performance", rv.performance),
            ("complexity", rv.complexity),
        ):
            if text and text.strip():
                parts.append(f"- pair reviewer {label}: {text.strip()[:1500]}")
    else:
        parts.append("Outcome: rejected.")
    parts.append(
        "`read_source` shows the code WITH this patch applied."
        if applied
        else "The patch was reverted, so `read_source` shows the code WITHOUT "
        "it; rely on the diff for the change itself."
    )
    return "\n".join(parts)


def _apply_for_judge(repo: Path, it: OptimizationResult) -> bool:
    """Re-apply a rejected (reverted) patch to the working tree so the judge
    reads the patched code; True when the tree now has it."""
    if it.accepted:
        return True
    try:
        for args in (("--check",), ()):
            subprocess.run(
                ["git", "apply", *args, "-"],
                cwd=repo,
                input=it.diff,
                text=True,
                capture_output=True,
                check=True,
            )
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def _unapply_for_judge(repo: Path, it: OptimizationResult) -> None:
    subprocess.run(
        ["git", "apply", "-R", "-"],
        cwd=repo,
        input=it.diff,
        text=True,
        capture_output=True,
        check=True,
    )


def judge_iteration(
    it: OptimizationResult,
    judge: ModelRoles,
    *,
    venv_python: Path,
    threshold: float,
    max_turns: int,
    max_minutes: float = 0,
    repo_dir: Path | None = None,
    emit: Callable[[str], None],
) -> tuple[dict, ConversationResult | None]:
    """Re-review a measured patch with the judge (advisory framing, so the
    judge assesses the patch itself rather than a gate decision). With
    ``repo_dir``, a rejected patch is re-applied for the review and then
    reverted, so ``read_source`` shows the patched code."""
    applied = _apply_for_judge(repo_dir, it) if repo_dir is not None else it.accepted
    try:
        rv = review_mod.review_patch(
            models=judge,
            diff=it.diff,
            baseline_wt=it.baseline_walltime,
            candidate_wt=it.candidate_walltime,
            baseline_cg=it.baseline_callgrind,
            candidate_cg=it.candidate_callgrind,
            gate_metric=it.gate_metric,
            threshold=threshold,
            accepted=it.accepted,
            gating=False,
            focus_label=(it.focus.qualname or it.focus.funcname) if it.focus else None,
            agent_summary=it.conversation.final_text if it.conversation else "",
            venv_python=venv_python,
            max_turns=max_turns,
            max_minutes=max_minutes,
            on_progress=lambda m: emit(f"judge: {m}"),
            measurement_passed=it.measurement_passed,
            outcome_note=_outcome_note(it, applied=applied),
        )
    except Exception as e:  # judge failures never fail the cell
        msg = f"{type(e).__name__}: {e}"
        return {"verdict": "error", "error": msg[-1000:]}, None
    finally:
        if applied and not it.accepted and repo_dir is not None:
            _unapply_for_judge(repo_dir, it)
    return (
        {
            "verdict": rv.verdict,
            "summary": rv.summary,
            "performance": rv.performance,
            "complexity": rv.complexity,
            "memory": rv.memory,
            "error": rv.error,
        },
        rv.conversation,
    )


# ---------------------------------------------------------------------------
# Cell
# ---------------------------------------------------------------------------


def _spinwright_git_sha() -> str | None:
    root = Path(spinwright.__file__).resolve().parent.parent
    try:
        return _git(root, "rev-parse", "HEAD") if (root / ".git").exists() else None
    except RuntimeError:
        return None


def run_cell(
    suite: Suite,
    cell: Cell,
    out_dir: Path,
    *,
    workspace: Path | None = None,
    provider_factory: Callable[[str], tuple[Provider, str]] | None = None,
    emit: Callable[[str], None] | None = None,
    timeout_minutes: float = 0,
) -> CellOutcome:
    """Run ``cell`` and write ``<out_dir>/cell.json``. Never raises for
    model/run failures; those are recorded as ``status = "error"``.

    ``timeout_minutes`` (0: none) stops the cell wherever it is and records
    ``error_kind = "timeout"``, so a slow pair leaves a result instead of
    being killed by the CI job limit. It uses SIGALRM, so it only applies in
    the main thread on POSIX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    say = emit or (lambda m: print(f"[{cell.id}] {m}", file=sys.stderr, flush=True))
    factory = provider_factory or factory_mod.make_provider
    case = suite.case(cell.case)
    data: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "suite": {
            "name": suite.name,
            "hash": suite.hash,
            "commit": suite.commit_for(case),
            "case_hash": case.hash,
        },
        "cell": cell.to_dict(),
        "nodeid": case.nodeid,
        "spinwright": {
            "version": spinwright.__version__,
            "git_sha": _spinwright_git_sha(),
        },
        "status": "error",
        "error_kind": None,
        "error": None,
        "stage": "setup",
    }
    started = time.monotonic()
    loop_result = None
    reg = None
    restore_alarm = _arm_timeout(timeout_minutes)
    try:
        cfg = suite.spinwright_config()
        data["stage"] = "models"
        models = factory_mod.make_roles(cell.supervisor, cell.worker, factory=factory)
        judge_provider, judge_id = factory(cell.judge)
        judge_role = factory_mod.ModelRole(
            spec=cell.judge, provider=judge_provider, model_id=judge_id
        )
        judge = ModelRoles(supervisor=judge_role, worker=judge_role)

        data["stage"] = "workspace"
        ws = prepare_workspace(
            suite,
            workspace,
            branch=f"spinwright/eval-{cell.id}",
            emit=say,
            commit=suite.commit_for(case),
        )
        ws, harness = install_harness(ws, suite, case, cfg.corpus.dir)
        venv_python = venv_mod.python_executable(ws)

        data["stage"] = "loop"
        say(f"loop: {cell.supervisor} + {cell.worker}")
        loop_result = loop_mod.run_loop(
            ws=ws, extraction_path=harness, config=cfg, models=models, on_progress=say
        )

        accepted = [
            loop_result.iterations[i].commit_sha
            for i in loop_result.accepted_indices
            if loop_result.iterations[i].commit_sha
        ]
        if accepted:
            data["stage"] = "regression"
            paths = case.regression or (case.nodeid.split("::")[0],)
            say(f"regression check: {' '.join(paths)}")
            reg = regression_mod.run_regression_check(
                ws=ws,
                accepted_commits=accepted,
                venv_python=venv_python,
                pytest_args=tuple(paths),
            )

        data["stage"] = "judge"
        iterations = []
        judge_convs = []
        for it in loop_result.iterations:
            verdict = None
            # The same patches the pair's own reviewer saw: measured, verify
            # passing, with a diff.
            if it.review is not None and it.diff.strip():
                say(f"judge ({cell.judge}) reviewing the patch")
                verdict, jconv = judge_iteration(
                    it,
                    judge,
                    venv_python=venv_python,
                    threshold=cfg.measurement.improvement_threshold,
                    max_turns=cfg.budget.max_review_turns,
                    max_minutes=cfg.budget.max_review_minutes,
                    repo_dir=ws.repo_dir,
                    emit=say,
                )
                judge_convs.append(jconv)
            iterations.append(_iteration_summary(it, verdict))

        pair_sup = [it.conversation for it in loop_result.iterations] + [
            it.review.conversation if it.review else None
            for it in loop_result.iterations
        ]
        pair_wrk = [w for it in loop_result.iterations for w in it.worker_conversations]
        dropped = set(reg.dropped_commits) if reg else set()
        surviving = [
            loop_result.iterations[i]
            for i in loop_result.accepted_indices
            if loop_result.iterations[i].commit_sha not in dropped
        ]
        surviving_judged = [
            iterations[loop_result.iterations.index(it)]["judge"] for it in surviving
        ]
        best = max(
            (s for s in iterations if s["improvement_pct"] is not None),
            key=lambda s: s["improvement_pct"],
            default=None,
        )
        data.update(
            status="ok" if loop_result.success else "error",
            stage="done",
            stop_reason=loop_result.stop_reason,
            loop_failure=loop_result.failure_reason,
            accepted=len(surviving),
            regression=(
                None
                if reg is None
                else {
                    "passed": reg.passed,
                    "dropped": len(reg.dropped_commits),
                    "fallback": reg.fallback_used,
                }
            ),
            success=bool(surviving)
            and all(
                (j or {}).get("verdict") != "not_recommended" for j in surviving_judged
            ),
            best=best,
            final_vs_baseline_pct=_final_gain(loop_result),
            iterations=iterations,
            tokens={
                "supervisor": _tokens(pair_sup),
                "worker": _tokens(pair_wrk),
                "judge": _tokens(judge_convs),
            },
        )
        if not loop_result.success:
            msg = loop_result.failure_reason or loop_result.stop_reason
            data["error"] = msg
            data["error_kind"] = (
                "baseline"
                if loop_result.stop_reason == "baseline_verify_failed"
                else classify_error(msg or "")
            )
    except CellTimeout:
        data["status"] = "error"
        data["error"] = (
            f"cell exceeded its {timeout_minutes:g}-minute limit at stage "
            f"{data['stage']}"
        )
        data["error_kind"] = "timeout"
        say(data["error"])
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        data["error"] = (msg + "\n" + traceback.format_exc(limit=6))[-4000:]
        data["error_kind"] = classify_error(msg)
        say(f"cell failed at stage {data['stage']}: {msg[:300]}")
    finally:
        restore_alarm()
    data["elapsed_seconds"] = round(time.monotonic() - started, 1)

    if loop_result is not None:
        try:
            run_log.write_run_directory(
                runs_root=out_dir,
                run_id="run",
                pr_draft=None,
                loop_result=loop_result,
                regression=reg,
                extra_metadata={"eval_cell": cell.to_dict(), "suite": data["suite"]},
            )
            diffs = [it.diff for it in loop_result.iterations if it.diff.strip()]
            if diffs:
                (out_dir / "diff.patch").write_text("\n".join(diffs))
        except Exception as e:  # never lose cell.json over the extras
            data["write_error"] = f"{type(e).__name__}: {e}"
    path = out_dir / CELL_FILE
    path.write_text(json.dumps(data, indent=2, default=str))
    return CellOutcome(path=path, data=data)


class CellTimeout(BaseException):
    """Raised by the SIGALRM handler. A BaseException, so the ``except
    Exception`` blocks inside the loop (e.g. the advisory review) don't
    swallow it."""


def _arm_timeout(minutes: float) -> Callable[[], None]:
    """Arm a SIGALRM that raises ``CellTimeout``; returns the disarm
    function. A no-op off the main thread or without SIGALRM."""
    if (
        minutes <= 0
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        return lambda: None

    def _handler(signum, frame):
        raise CellTimeout()

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, minutes * 60)

    def _disarm() -> None:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

    return _disarm


def _final_gain(loop_result) -> float | None:
    """Primary-metric gain of the final state over the loop's baseline."""
    b = loop_result.baseline
    if b is None:
        return None
    if b.callgrind and loop_result.final_callgrind and b.callgrind.instructions > 0:
        return _pct(
            1 - loop_result.final_callgrind.instructions / b.callgrind.instructions
        )
    if b.walltime and loop_result.final_walltime and b.walltime.median_seconds > 0:
        return _pct(
            1 - loop_result.final_walltime.median_seconds / b.walltime.median_seconds
        )
    return None
