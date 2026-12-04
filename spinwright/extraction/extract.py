from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import spinwright
from spinwright.config import Config
from spinwright.extraction import eligibility
from spinwright.llm.dispatch import ConversationResult, run_conversation
from spinwright.llm.factory import ModelRoles
from spinwright.measurement import walltime
from spinwright.measurement.runner import DriverError
from spinwright.optimization import review as review_mod
from spinwright.repo import format as format_mod
from spinwright.repo import venv as venv_mod
from spinwright.repo import workspace as workspace_mod
from spinwright.repo.workspace import Workspace
from spinwright.tools import process, registry, source


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class ExtractionResult:
    success: bool
    nodeid: str
    extraction_path: Path | None
    notes_path: Path | None
    commit_sha: str | None
    sanity_passed: bool
    sanity_error: str | None
    conversation: ConversationResult | None  # the worker's writing conversation
    failure_reason: str | None = None
    eligibility_reasons: list[eligibility.Reason] = field(default_factory=list)
    # Supervisor reviews in order (the last is final) and the worker's
    # revision conversations between them.
    reviews: list[review_mod.ExtractionReview] = field(default_factory=list)
    revision_conversations: list[ConversationResult] = field(default_factory=list)
    # Median seconds per run() call of the committed harness (None if the
    # timing failed) and the worker's sizing conversations (min_run_seconds).
    run_seconds: float | None = None
    sizing_conversations: list[ConversationResult] = field(default_factory=list)


def extract(
    *,
    ws: Workspace,
    nodeid: str,
    config: Config,
    models: ModelRoles,
    on_progress: Callable[[str], None] | None = None,
) -> ExtractionResult:
    """Extract a single test into a measurement harness.

    The worker model writes the harness; the orchestrator sanity-checks it
    (setup → run → verify); the supervisor reviews it for fidelity to the
    original test. On "revise", the worker gets up to
    ``budget.max_extraction_revisions`` revision rounds. The review is
    advisory: a harness that passes the sanity check is committed either way,
    with the final verdict recorded in NOTES.md.

    The caller is responsible for confirming eligibility ahead of time; we
    re-check here as a safety net so a buggy caller doesn't write garbage
    extractions. On failure (sanity check fails or the conversation never
    produces the file), nothing is committed.
    """
    emit = on_progress or (lambda _msg: None)
    test_path = (ws.repo_dir / nodeid.split("::")[0]).resolve()
    if not test_path.exists():
        return _failure(nodeid, f"test source file not found: {test_path}")

    elig = eligibility.check(
        test_path,
        nodeid,
        allow_pure_conftest_imports=config.eligibility.allow_pure_conftest_imports,
    )
    if not elig.eligible:
        return ExtractionResult(
            success=False,
            nodeid=nodeid,
            extraction_path=None,
            notes_path=None,
            commit_sha=None,
            sanity_passed=False,
            sanity_error=None,
            conversation=None,
            failure_reason="test is ineligible for extraction",
            eligibility_reasons=list(elig.reasons),
        )

    test_meta = source.get_test_source(ws.repo_dir, nodeid)
    sanitized_id = sanitize_test_id(nodeid)
    target_path = (ws.repo_dir / config.corpus.dir / f"{sanitized_id}.py").resolve()
    notes_path = target_path.with_suffix(".NOTES.md")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_init_py(target_path.parent)

    tools = registry.build_extraction_tools(
        workspace_root=ws.root,
        repo_dir=ws.repo_dir,
        venv_python=venv_mod.python_executable(ws),
    )
    min_run = config.measurement.min_run_seconds
    system_prompt = _build_system_prompt(min_run_seconds=min_run)
    user_message = _build_user_message(
        nodeid=nodeid, test_meta=test_meta, target_path=target_path
    )
    max_turns = config.budget.max_extraction_turns
    emit(f"worker {models.worker.spec} writing the harness…")
    conversation = run_conversation(
        models.worker.provider,
        model=models.worker.model_id,
        system=system_prompt,
        initial_user_message=user_message,
        tools=tools,
        max_turns=max_turns,
        on_progress=lambda msg: emit(f"  worker: {msg}"),
    )

    if not target_path.exists():
        return ExtractionResult(
            success=False,
            nodeid=nodeid,
            extraction_path=None,
            notes_path=None,
            commit_sha=None,
            sanity_passed=False,
            sanity_error=None,
            conversation=conversation,
            failure_reason=(
                f"conversation ended ({conversation.stop_reason}) without writing "
                f"the extraction file at {target_path}"
            ),
        )

    sanity_ok, sanity_err = _sanity_check(ws, target_path)
    if not sanity_ok:
        return ExtractionResult(
            success=False,
            nodeid=nodeid,
            extraction_path=target_path,
            notes_path=None,
            commit_sha=None,
            sanity_passed=False,
            sanity_error=sanity_err,
            conversation=conversation,
            failure_reason="extraction file did not pass setup/run/verify sanity check",
        )

    # Sizing: the harness must take at least min_run_seconds per run() call.
    # Measured by the orchestrator (the same timeit driver as the gate); a
    # short harness goes back to the worker with the number. A sizing round
    # that breaks the sanity check is rolled back.
    run_seconds = _time_run(ws, target_path)
    sizing_conversations: list[ConversationResult] = []
    while (
        run_seconds is not None
        and run_seconds < min_run
        and len(sizing_conversations) < config.budget.max_extraction_sizing_rounds
    ):
        passing_text = target_path.read_text()
        emit(
            f"harness run() takes {run_seconds * 1e3:.3f} ms (< "
            f"{min_run * 1e3:g} ms); worker enlarging the workload…"
        )
        sizing_conversations.append(
            run_conversation(
                models.worker.provider,
                model=models.worker.model_id,
                system=system_prompt,
                initial_user_message=_build_sizing_message(
                    target_path=target_path,
                    run_seconds=run_seconds,
                    min_run_seconds=min_run,
                ),
                tools=tools,
                max_turns=max_turns,
                on_progress=lambda msg: emit(f"  worker: {msg}"),
            )
        )
        ok, err = (
            _sanity_check(ws, target_path)
            if target_path.exists()
            else (False, "harness file deleted")
        )
        if not ok:
            emit(f"sizing broke the sanity check; keeping the prior harness ({err})")
            target_path.write_text(passing_text)
            break
        run_seconds = _time_run(ws, target_path)
    if run_seconds is not None:
        emit(f"harness run(): {run_seconds * 1e3:.3f} ms per call")

    # The harness is committed to the target repo, so it should pass the
    # repo's own format and lint ([pr] format_command / lint_command). Lint
    # findings go back to the worker (budget.max_lint_rounds); a fix that
    # breaks the sanity check is rolled back.
    harness_rel = str(target_path.relative_to(ws.repo_dir.resolve()))
    lint_left = _format_and_lint(
        ws,
        config,
        harness_rel,
        target_path=target_path,
        fix=lambda task: run_conversation(
            models.worker.provider,
            model=models.worker.model_id,
            system=system_prompt,
            initial_user_message=task,
            tools=tools,
            max_turns=max_turns,
            on_progress=lambda msg: emit(f"  worker: {msg}"),
        ),
        emit=emit,
    )

    # Supervisor review (advisory): on "revise", the worker gets up to
    # max_extraction_revisions rounds with the feedback. A revision that
    # breaks the sanity check is rolled back to the last passing harness.
    venv_python = venv_mod.python_executable(ws)

    def _review() -> review_mod.ExtractionReview:
        emit(f"supervisor {models.supervisor.spec} reviewing the harness…")
        rv = review_mod.review_extraction(
            models=models,
            nodeid=nodeid,
            test_source=test_meta["source"],
            harness_source=target_path.read_text(),
            venv_python=venv_python,
            max_turns=max_turns,
            on_progress=lambda msg: emit(f"  reviewer: {msg}"),
        )
        emit(f"harness review verdict: {rv.verdict}")
        return rv

    reviews = [_review()]
    revision_conversations: list[ConversationResult] = []
    while (
        reviews[-1].verdict == "revise"
        and len(revision_conversations) < config.budget.max_extraction_revisions
    ):
        passing_text = target_path.read_text()
        emit("worker revising the harness per review feedback…")
        revision_conversations.append(
            run_conversation(
                models.worker.provider,
                model=models.worker.model_id,
                system=system_prompt,
                initial_user_message=_build_revision_message(
                    target_path=target_path, feedback=reviews[-1].feedback
                ),
                tools=tools,
                max_turns=max_turns,
                on_progress=lambda msg: emit(f"  worker: {msg}"),
            )
        )
        ok, err = (
            _sanity_check(ws, target_path)
            if target_path.exists()
            else (False, "harness file deleted")
        )
        if not ok:
            emit(f"revision broke the sanity check; keeping the prior harness ({err})")
            target_path.write_text(passing_text)
            break
        reviews.append(_review())

    # Time the final harness (review revisions may have changed it).
    if revision_conversations:
        run_seconds = _time_run(ws, target_path)
    _write_notes(
        notes_path=notes_path,
        ws=ws,
        nodeid=nodeid,
        test_meta=test_meta,
        review=reviews[-1],
        revisions=len(revision_conversations),
        models=models,
        run_seconds=run_seconds,
        min_run_seconds=min_run,
        sizing_rounds=len(sizing_conversations),
        lint_command=config.pr.lint_command.strip() or None,
        lint_left=lint_left,
    )
    paths_to_commit = [target_path, notes_path]
    init_py = target_path.parent / "__init__.py"
    if init_py.exists():
        paths_to_commit.append(init_py)
    commit_sha = workspace_mod.commit(
        ws,
        paths_to_commit,
        message=f"spinwright: extract {nodeid}",
    )

    return ExtractionResult(
        success=True,
        nodeid=nodeid,
        extraction_path=target_path,
        notes_path=notes_path,
        commit_sha=commit_sha,
        sanity_passed=True,
        sanity_error=None,
        conversation=conversation,
        reviews=reviews,
        revision_conversations=revision_conversations,
        run_seconds=run_seconds,
        sizing_conversations=sizing_conversations,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_SANITIZE_RE = re.compile(r"[^A-Za-z0-9]+")


def sanitize_test_id(nodeid: str) -> str:
    """Turn a pytest nodeid into a filesystem-safe identifier.

    ``tests/test_foo.py::TestThing::test_bar`` →
    ``tests_test_foo__TestThing__test_bar`` (without ``.py`` extension).
    Strips parametrize ``[...]`` suffixes since one extraction covers all
    parameter values (parametrized tests are ineligible at the AST stage
    anyway, but the function stays robust).

    Harnesses live in the target repo, so the name must not match pytest's
    default ``python_files`` patterns (``test_*.py`` / ``*_test.py``) or the
    target's own test run would collect them. A leading ``test_`` gets an
    ``sw_`` prefix (``test_foo.py::test_bar`` → ``sw_test_foo__test_bar``) and
    a trailing ``_test`` gets an ``_sw`` suffix.
    """
    rel_path, *parts = nodeid.split("::")
    parts = [p.split("[", 1)[0] for p in parts]
    rel_path = rel_path.removesuffix(".py")
    pieces = [rel_path, *parts]
    name = "__".join(_SANITIZE_RE.sub("_", p).strip("_") for p in pieces)
    if name.startswith("test_") or name == "test":
        name = f"sw_{name}"
    if name.endswith("_test"):
        name = f"{name}_sw"
    return name


def _ensure_init_py(directory: Path) -> None:
    init = directory / "__init__.py"
    if not init.exists():
        init.write_text("")


def _failure(nodeid: str, reason: str) -> ExtractionResult:
    return ExtractionResult(
        success=False,
        nodeid=nodeid,
        extraction_path=None,
        notes_path=None,
        commit_sha=None,
        sanity_passed=False,
        sanity_error=None,
        conversation=None,
        failure_reason=reason,
    )


def _sanity_check(ws: Workspace, extraction_path: Path) -> tuple[bool, str | None]:
    """Run setup → run → verify once inside the target venv, return (ok, err)."""
    return process.sanity_check(
        venv_mod.python_executable(ws), extraction_path, cwd=ws.repo_dir
    )


def _format_and_lint(
    ws: Workspace,
    config: Config,
    harness_rel: str,
    *,
    target_path: Path,
    fix: Callable[[str], ConversationResult],
    emit: Callable[[str], None],
) -> str | None:
    """Format the (uncommitted) harness, lint it, and give the worker up to
    ``budget.max_lint_rounds`` rounds to fix findings. Returns the findings
    still present (None when clean or no linter is configured)."""
    format_command = config.pr.format_command.strip()
    lint_command = config.pr.lint_command.strip()

    def _format() -> None:
        if format_command:
            fr = format_mod.format_working_tree(ws, format_command, [harness_rel])
            if fr.error:
                emit(f"harness formatting skipped: {fr.error.splitlines()[0]}")

    _format()
    if not lint_command:
        return None
    lr = format_mod.run_lint(ws, lint_command, [harness_rel])
    rounds = 0
    while not lr.error and not lr.ok:
        if rounds >= config.budget.max_lint_rounds:
            emit("harness lint findings remain after the lint-fix round(s)")
            return lr.output
        rounds += 1
        emit(f"worker fixing harness lint findings (round {rounds})…")
        passing = target_path.read_text()
        fix(format_mod.lint_fix_task(lr.output, [harness_rel]))
        ok, err = (
            _sanity_check(ws, target_path)
            if target_path.exists()
            else (False, "harness file deleted")
        )
        if not ok:
            emit(f"lint fix broke the sanity check; keeping the prior harness ({err})")
            target_path.write_text(passing)
            return lr.output
        _format()
        lr = format_mod.run_lint(ws, lint_command, [harness_rel])
    if lr.error:
        emit(f"harness lint skipped: {lr.error.splitlines()[0]}")
    return None


def _time_run(ws: Workspace, extraction_path: Path) -> float | None:
    """Median seconds per run() call (one timeit repeat), or None on failure."""
    try:
        wt, _ = walltime.measure(
            venv_mod.python_executable(ws),
            extraction_path,
            repeats=1,
            cwd=ws.repo_dir,
        )
    except (DriverError, OSError):
        return None
    return wt.median_seconds


def _write_notes(
    *,
    notes_path: Path,
    ws: Workspace,
    nodeid: str,
    test_meta: dict,
    review: review_mod.ExtractionReview | None = None,
    revisions: int = 0,
    models: ModelRoles | None = None,
    run_seconds: float | None = None,
    min_run_seconds: float | None = None,
    sizing_rounds: int = 0,
    lint_command: str | None = None,
    lint_left: str | None = None,
) -> None:
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    # Convert the source path to repo-relative so absolute paths (which include
    # /Users/<name>/...) don't end up committed to the target repo's history.
    src_path = Path(test_meta["path"])
    try:
        src_rel = str(src_path.resolve().relative_to(ws.repo_dir.resolve()))
    except ValueError:
        # Source lives outside the repo somehow — keep the basename only, not
        # the absolute path with usernames embedded.
        src_rel = src_path.name
    notes_path.write_text(
        f"# Extraction notes for `{nodeid}`\n\n"
        f"- Source nodeid: `{nodeid}`\n"
        f"- Source path (repo-relative): `{src_rel}`\n"
        f"- Source kind: {test_meta['kind']}\n"
        f"- Source commit SHA: `{ws.base_sha}`\n"
        f"- Extraction date (UTC): {now}\n"
        f"- Spinwright version: {spinwright.__version__}\n"
        + (
            f"- Written by (worker): `{models.worker.spec}`\n"
            f"- Reviewed by (supervisor): `{models.supervisor.spec}`\n"
            if models is not None
            else ""
        )
        + _timing_notes(run_seconds, min_run_seconds, sizing_rounds)
        + (
            f"- Lint (`{lint_command}`): "
            + (
                "clean\n"
                if lint_left is None
                else "findings remain:\n\n```\n" + lint_left.strip() + "\n```\n\n"
            )
            if lint_command
            else ""
        )
        + (_review_notes(review, revisions) if review is not None else "")
    )


def _timing_notes(
    run_seconds: float | None, min_run_seconds: float | None, sizing_rounds: int
) -> str:
    if run_seconds is None:
        return ""
    line = f"- run() per call: {run_seconds * 1e3:.3f} ms"
    if min_run_seconds is not None:
        line += f" (minimum {min_run_seconds * 1e3:g} ms"
        if run_seconds < min_run_seconds:
            line += "; below the minimum after the sizing limit"
        line += f"; sizing rounds: {sizing_rounds})"
    return line + "\n"


def _review_notes(review: review_mod.ExtractionReview, revisions: int) -> str:
    lines = [
        "",
        "## Supervisor review",
        "",
        f"- Verdict: **{review.verdict}**"
        + (
            " (advisory; committed after the revision limit)"
            if review.verdict == "revise"
            else ""
        ),
        f"- Revision rounds: {revisions}",
    ]
    if review.error:
        lines.append(f"- Review error: {review.error}")
    if review.feedback.strip():
        lines += ["", review.feedback.strip()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


_SYSTEM_PROMPT_TEMPLATE = """\
You are Spinwright's extraction agent. Your job is to convert a pytest test \
into a measurement harness with three functions: setup, run, and verify.

Tests are designed to be fast, but a harness must measure the operation at a \
meaningful scale: one run() call must take at least __MIN_RUN_MS__ ms (aim for \
roughly __MIN_RUN_MS__-__AIM_MS__ ms, and well under a second). Below that, timings \
are dominated by call overhead and improvements that matter at realistic sizes \
can't show. Reach it by enlarging the inputs the test builds (more rows, \
columns, elements, labels or groups), keeping the shape of the data (dtypes, \
index types, duplication, ordering) the test relies on. Prefer larger inputs \
over calling the same thing repeatedly; when the operation is inherently \
small, looping over several distinct inputs inside run() is acceptable. The \
orchestrator times run() and sends the harness back if it is too fast.

The harness will be invoked many times under timeit and (on Linux) Callgrind \
to measure the cost of the operation under test, then once at the end to \
verify correctness. The contract for the three functions is exact:

```python
def setup() -> dict:
    \"\"\"Build inputs and any state required by run(). Called once per
    measurement session. Must be deterministic — seed any RNGs here.
    Pure-Python construction is fine; any I/O is forbidden.\"\"\"

def run(state: dict) -> None:
    \"\"\"The hot path under measurement. Called N times. Must not assert
    or mutate state in a way that changes subsequent calls. Should
    invoke the operation under test, optionally stashing the result on
    state for verify() to inspect. Sized so one call takes at least
    __MIN_RUN_MS__ ms (see above).\"\"\"

def verify(state: dict) -> None:
    \"\"\"Correctness check. Called once after the measurement loop.
    Adapts the original test's assertions to read from state.\"\"\"
```

Rules:
- run() must do real work — call into the target package's hot code. Do not
  inline a Python-only re-implementation of what the package does.
- run() must NOT contain assertions or prints.
- setup() must seed any RNG that the operation depends on. Prefer
  numpy.random.default_rng(seed) for generated data: the stdlib `random`
  module is flagged by common linters (e.g. ruff S311) that the target repo's
  CI may run on the harness. If no randomness is used, no seeding is needed.
- The harness is committed to the target repo, so keep it lint-clean: no
  unused imports or `noqa` comments, no bare `if len(x):` on arrays.
- No network, no subprocess, no filesystem access outside tempfile.
- Imports of the target package belong at module top-level, not inside the
  functions.

Workflow:
1. If you need to see other source (e.g., a helper the test calls), use
   read_source(qualname=...).
2. Write the extraction to the EXACT target path provided in the user message
   using write_file. If you need to revise, use edit_file or write_file again.
3. Sanity-check your extraction by calling run_python with a small script that
   does: import the file via importlib.util, call setup(), call run(state),
   call verify(state), and times a few run(state) calls with
   time.perf_counter() to confirm one call takes at least __MIN_RUN_MS__ ms.
   The orchestrator will run the same checks after you end the turn — but
   checking yourself first saves a round-trip.
4. When you're confident the extraction is correct, end the turn with a brief
   one-sentence confirmation. Do not produce a long summary.

You may end the turn without writing the extraction ONLY if the test cannot be
extracted (e.g., you discover hidden fixture use the AST check missed). In
that case, say so explicitly.
"""


def _build_system_prompt(*, min_run_seconds: float = 0.001) -> str:
    return _SYSTEM_PROMPT_TEMPLATE.replace(
        "__MIN_RUN_MS__", f"{min_run_seconds * 1e3:g}"
    ).replace("__AIM_MS__", f"{min_run_seconds * 2e4:g}")


def _build_user_message(*, nodeid: str, test_meta: dict, target_path: Path) -> str:
    lines = [
        f"Extract and refactor the test `{nodeid}` into a measurement harness.",
        "",
        f"Write the extraction to this exact path: `{target_path}`",
        "",
        f"Source file: `{test_meta['path']}`",
        f"Lines: {test_meta['lineno']}–{test_meta['end_lineno']}",
        f"Kind: {test_meta['kind']}",
    ]
    if test_meta.get("class_name"):
        lines.append(f"Class: `{test_meta['class_name']}`")
    if test_meta["decorators"]:
        lines.append("Decorators (already cleared by eligibility check):")
        for d in test_meta["decorators"]:
            lines.append(f"  {d}")
    lines.extend(
        [
            "",
            "Test source:",
            "```python",
            test_meta["source"],
            "```",
        ]
    )
    return "\n".join(lines)


def _build_sizing_message(
    *, target_path: Path, run_seconds: float, min_run_seconds: float
) -> str:
    return "\n".join(
        [
            f"You wrote the measurement harness at `{target_path}`. The "
            f"orchestrator timed it: one run() call takes "
            f"{run_seconds * 1e3:.3f} ms, below the {min_run_seconds * 1e3:g} ms "
            "minimum.",
            "",
            "Enlarge the workload in setup() so one run() call takes at least "
            f"{min_run_seconds * 1e3:g} ms (aim for "
            f"{min_run_seconds * 1e3:g}-{min_run_seconds * 2e4:g} ms). A factor of "
            f"about {max(min_run_seconds / max(run_seconds, 1e-9), 1) * 3:.0f}x "
            "more data is a reasonable first guess. Scale the inputs the test "
            "builds rather than repeating the same call, keep the data's shape "
            "and dtypes, and update verify() so it still checks the result "
            "(compute expected values in setup if needed).",
            "",
            "Edit the harness in place, re-run the sanity check and time a few "
            "run() calls with run_python, then end the turn with a "
            "one-sentence confirmation.",
        ]
    )


def _build_revision_message(*, target_path: Path, feedback: str) -> str:
    return "\n".join(
        [
            f"You previously wrote the measurement harness at `{target_path}`.",
            "A senior reviewer asked for these changes:",
            "",
            feedback.strip() or "(no specific feedback given)",
            "",
            "Revise the harness in place (edit_file or write_file at the same "
            "path), keeping the setup/run/verify contract and rules. Re-run "
            "the sanity check with run_python, then end the turn with a "
            "one-sentence confirmation.",
        ]
    )
