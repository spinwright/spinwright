from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from spinwright.llm.dispatch import ToolDefinition
from spinwright.profiling import analysis, cprofile
from spinwright.tools import edit, git, process, source


def build_extraction_tools(
    *,
    workspace_root: Path,
    repo_dir: Path,
    venv_python: Path,
    run_python_timeout: float = 30.0,
) -> list[ToolDefinition]:
    """Bind workspace context into the minimum tool set the extraction
    conversation needs (SPEC §8.1, §8.2 subset, §8.5, §8.6 subset)."""

    def _list_tests(args: dict) -> list[str]:
        return source.list_tests(
            venv_python=venv_python,
            repo_dir=repo_dir,
            pattern=args.get("pattern"),
        )

    def _get_test_source(args: dict) -> dict:
        return source.get_test_source(repo_dir=repo_dir, nodeid=args["nodeid"])

    def _read_source(args: dict) -> dict:
        return source.read_source(venv_python=venv_python, qualname=args["qualname"])

    def _write_file(args: dict) -> dict:
        result = edit.write_file(
            workspace_root=workspace_root,
            path=args["path"],
            content=args["content"],
        )
        return asdict(result)

    def _edit_file(args: dict) -> dict:
        result = edit.edit_file(
            workspace_root=workspace_root,
            path=args["path"],
            old_string=args["old_string"],
            new_string=args["new_string"],
        )
        return asdict(result)

    def _run_python(args: dict) -> dict:
        result = process.run_python(
            venv_python=venv_python,
            code=args["code"],
            cwd=repo_dir,
            timeout_seconds=args.get("timeout_seconds", run_python_timeout),
        )
        return asdict(result)

    return [
        ToolDefinition(
            name="list_tests",
            description=(
                "Enumerate pytest test nodeids in the target repository. "
                "Optionally filter by name pattern via the `-k` expression."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Optional pytest `-k` expression.",
                    },
                },
                "additionalProperties": False,
            },
            handler=_list_tests,
        ),
        ToolDefinition(
            name="get_test_source",
            description=(
                "Return the source code, line range, and decorators for a "
                "single test identified by its pytest nodeid."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "nodeid": {
                        "type": "string",
                        "description": "Pytest nodeid (e.g., tests/test_foo.py::test_bar).",
                    },
                },
                "required": ["nodeid"],
                "additionalProperties": False,
            },
            handler=_get_test_source,
        ),
        ToolDefinition(
            name="read_source",
            description=(
                "Resolve a dotted Python qualname to its source file, line "
                "number, and source code. Runs `inspect.getsourcelines` "
                "inside the target venv."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "qualname": {
                        "type": "string",
                        "description": "e.g., static_frame.core.index.Index._loc_to_iloc",
                    },
                },
                "required": ["qualname"],
                "additionalProperties": False,
            },
            handler=_read_source,
        ),
        ToolDefinition(
            name="write_file",
            description=(
                "Create or overwrite a file inside the workspace. Path must "
                "be relative to the workspace root or absolute and inside it."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=_write_file,
        ),
        ToolDefinition(
            name="edit_file",
            description=(
                "Replace `old_string` with `new_string` inside an existing "
                "workspace file. `old_string` must occur exactly once — "
                "include surrounding context if needed to make it unique."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
            handler=_edit_file,
        ),
        ToolDefinition(
            name="run_python",
            description=(
                "Run a short Python snippet via the target venv's Python. "
                "Use for import sanity checks, quick prints, or running an "
                "extraction module's setup/run/verify by hand. Captures "
                "stdout/stderr and returncode."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source executed with `python -c`.",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "description": "Override the default 30s timeout.",
                    },
                },
                "required": ["code"],
                "additionalProperties": False,
            },
            handler=_run_python,
        ),
    ]


_SUPERVISOR_READONLY_TOOLS = (
    "profile_cprofile",
    "read_source",
    "read_lines",
    "git_diff",
)


def build_supervisor_tools(
    *,
    delegate: Callable[[dict], Any],
    refocus: Callable[[dict], Any] | None = None,
    measure: Callable[[dict], Any] | None = None,
    **worker_kwargs: Any,
) -> list[ToolDefinition]:
    """Tools for the optimization supervisor: read-only analysis
    (``profile_cprofile``, ``read_source``, ``git_diff``) plus
    ``delegate_to_worker``, whose handler (``delegate``) runs a worker
    conversation. The supervisor cannot edit files or run code itself.
    ``worker_kwargs`` are the ``build_worker_tools`` arguments."""
    readonly = [
        t
        for t in build_worker_tools(**worker_kwargs)
        if t.name in _SUPERVISOR_READONLY_TOOLS
    ]
    refocus_tools = (
        [
            ToolDefinition(
                name="refocus",
                description=(
                    "Make another function the attempt's focus and get its full "
                    "analysis in one call: call graph (callers/callees), hottest "
                    "lines, and source. Use it when the real work is elsewhere "
                    "(e.g. a caller invoking the focus in a loop, or a callee "
                    "doing most of its work); one refocus replaces several "
                    "separate read_source / profile_lines / call_graph calls."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "qualname": {
                            "type": "string",
                            "description": (
                                "Dotted name (pkg.mod.Class.method) or a cProfile "
                                "location 'path/to/file.py:LINE:funcname'."
                            ),
                        },
                    },
                    "required": ["qualname"],
                    "additionalProperties": False,
                },
                handler=refocus,
            )
        ]
        if refocus is not None
        else []
    )
    measure_tools = (
        [
            ToolDefinition(
                name="measure_candidate",
                description=(
                    "Measure the current working tree with the orchestrator's "
                    "own wall-time measurement (the same as for the final "
                    "gate decision, minus Callgrind) and compare it with this "
                    "attempt's baseline: medians, % improvement vs the "
                    "threshold, verify() result, peak memory. Limited uses; "
                    "use it to decide whether a delegated patch is good "
                    "enough or worth another iteration, instead of profiling."
                ),
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                handler=measure,
            )
        ]
        if measure is not None
        else []
    )
    return [
        *readonly,
        *refocus_tools,
        *measure_tools,
        *_build_analysis_tools(
            venv_python=worker_kwargs["venv_python"],
            extraction_path=worker_kwargs["extraction_path"],
            repo_dir=worker_kwargs["repo_dir"],
        ),
        ToolDefinition(
            name="delegate_to_worker",
            description=(
                "Hand a concrete task to the worker model, which can read "
                "source, profile, edit and write files, run Python snippets, "
                "and revert changes. Give precise, self-contained "
                "instructions (which file and function, what to change, how "
                "to sanity-check). Returns the worker's summary, its stop "
                "reason, and the resulting working-tree diff."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Self-contained instructions for the worker.",
                    },
                },
                "required": ["task"],
                "additionalProperties": False,
            },
            handler=delegate,
        ),
    ]


def _build_analysis_tools(
    *, venv_python: Path, extraction_path: Path, repo_dir: Path
) -> list[ToolDefinition]:
    """Supervisor-only analysis beyond cProfile (``profiling.analysis``)."""

    def _profile_lines(args: dict) -> dict:
        return analysis.line_profile(
            venv_python,
            extraction_path,
            args["qualname"],
            cwd=repo_dir,
            iterations=int(args.get("iterations", 50)),
        )

    def _call_graph(args: dict) -> dict:
        min_percent = min(max(float(args.get("min_percent", 0.5)), 0.05), 20.0)
        return analysis.call_tree(
            venv_python,
            extraction_path,
            args.get("qualname") or "",
            cwd=repo_dir,
            node_threshold=min_percent / 100,
        )

    def _profile_sampling(args: dict) -> dict:
        seconds = min(max(float(args.get("seconds", 2.0)), 0.5), 10.0)
        return analysis.sampling_profile(
            venv_python, extraction_path, cwd=repo_dir, seconds=seconds
        )

    qualname_schema = {
        "type": "string",
        "description": (
            "Dotted name, e.g. pkg.mod.func or pkg.mod.Class.method; or a "
            "cProfile location 'path/to/file.py:LINE:funcname'."
        ),
    }
    return [
        ToolDefinition(
            name="profile_lines",
            description=(
                "Line-profile ONE function while run() executes: per-line "
                "hits, time, and % of the function's time (top lines only). "
                "Use it to find which loop or statement inside a hot function "
                "dominates."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "qualname": qualname_schema,
                    "iterations": {
                        "type": "integer",
                        "description": "run() calls to profile (default 50).",
                    },
                },
                "required": ["qualname"],
                "additionalProperties": False,
            },
            handler=_profile_lines,
        ),
        ToolDefinition(
            name="call_graph",
            description=(
                "The deep call graph (cProfile, like gprof2dot) as an indented "
                "tree: every function above a time threshold, with % of run()'s "
                "time through each call edge, call counts, and self time per "
                "function, plus a 'most self time' summary. Omit `qualname` "
                "for the whole run (start here to see bottlenecks several "
                "levels below the focus); pass one to see the tree below that "
                "function. Each line's [id] function can be passed (as "
                "'path:LINE:funcname' from its label) to profile_lines or "
                "refocus."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "qualname": {
                        **qualname_schema,
                        "description": (
                            "Optional root function (dotted name or "
                            "'path/to/file.py:LINE:funcname'); omit for run()."
                        ),
                    },
                    "min_percent": {
                        "type": "number",
                        "description": (
                            "Hide functions under this % of run()'s time (default 0.5)."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            handler=_call_graph,
        ),
        ToolDefinition(
            name="profile_sampling",
            description=(
                "Sampling profile (pyinstrument) of run() as a wall-time call "
                "tree. Low overhead, so it's more accurate than cProfile for "
                "code made of many small calls, and it attributes C/NumPy "
                "time to the Python line that called it."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "number",
                        "description": "Sampling duration, 0.5-10 (default 2).",
                    },
                },
                "additionalProperties": False,
            },
            handler=_profile_sampling,
        ),
    ]


def build_worker_tools(
    *,
    workspace_root: Path,
    repo_dir: Path,
    venv_python: Path,
    extraction_path: Path,
    run_python_timeout: float = 30.0,
    profile_default_iterations: int = 1000,
    diff_fn: Callable[[], str] | None = None,
) -> list[ToolDefinition]:
    """Tools for the optimization worker (which writes the patch).

    Wraps the read/edit subset of the extraction toolset plus profiling and
    git-revert. The extraction path is closed over so the LLM doesn't have to
    pass it on every profile call. ``diff_fn`` backs the ``git_diff`` tool
    (default: tracked changes only); the orchestrator passes one that also
    includes newly created source files.
    """

    def _read_source(args: dict) -> dict:
        return source.cap_source(
            source.read_source(venv_python=venv_python, qualname=args["qualname"])
        )

    def _read_lines(args: dict) -> dict:
        return source.read_lines(
            workspace_root, args["path"], args["start"], args["end"]
        )

    def _edit_file(args: dict) -> dict:
        result = edit.edit_file(
            workspace_root=workspace_root,
            path=args["path"],
            old_string=args["old_string"],
            new_string=args["new_string"],
        )
        return asdict(result)

    def _write_file(args: dict) -> dict:
        result = edit.write_file(
            workspace_root=workspace_root,
            path=args["path"],
            content=args["content"],
        )
        return asdict(result)

    def _run_python(args: dict) -> dict:
        result = process.run_python(
            venv_python=venv_python,
            code=args["code"],
            cwd=repo_dir,
            timeout_seconds=args.get("timeout_seconds", run_python_timeout),
        )
        return asdict(result)

    def _profile_cprofile(args: dict) -> dict:
        excludes = tuple(args.get("exclude_paths", ()))
        iterations = args.get("iterations", profile_default_iterations)
        sort_by = args.get("sort_by", "cumtime")
        limit = args.get("limit", 25)
        # Default scope: target-repo entries only. The LLM can opt out by
        # passing include_external=true (e.g. to verify a hot numpy call
        # site, though it can usually just read_source the qualname instead).
        include_prefix = (
            None if args.get("include_external") else str(repo_dir.resolve())
        )
        result = cprofile.profile_cprofile(
            venv_python,
            extraction_path,
            iterations=iterations,
            include_prefix=include_prefix,
            exclude_paths=excludes,
        )
        top = cprofile.top_entries(result, by=sort_by, limit=limit)
        return {
            "iterations": result.iterations,
            "total_seconds": result.total_seconds,
            "verify_passed": result.verify_passed,
            "verify_error": result.verify_error,
            "sort_by": sort_by,
            "entries": [asdict(e) for e in top],
        }

    def _git_diff(args: dict) -> str:
        return diff_fn() if diff_fn is not None else git.git_diff(repo_dir)

    def _sanity_check(args: dict) -> dict:
        ok, err = process.sanity_check(venv_python, extraction_path, cwd=repo_dir)
        return {"passed": ok, "error": err}

    def _git_revert_path(args: dict) -> dict:
        result = git.git_revert_path(
            workspace_root=workspace_root,
            repo_dir=repo_dir,
            path=args["path"],
        )
        return asdict(result)

    def _git_revert_all(args: dict) -> dict:
        result = git.git_revert_all(repo_dir=repo_dir)
        return asdict(result)

    return [
        ToolDefinition(
            name="sanity_check",
            description=(
                "Import the extraction harness and run setup() → run(state) → "
                "verify(state) once against the current working tree. Returns "
                "{passed, error}. This is the check to run after editing; it "
                "does not time anything (the orchestrator measures performance)."
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_sanity_check,
        ),
        ToolDefinition(
            name="profile_cprofile",
            description=(
                "Profile the extraction's run() under cProfile. By default "
                "returns only functions defined inside the target repo, "
                "sorted by `sort_by` (default cumtime). Pass "
                "`include_external=true` to also see stdlib / third-party "
                "functions (rare — usually you can just `read_source` the "
                "qualname of an interesting call site instead). `exclude_paths` "
                "is a secondary filter: substring matches dropped from "
                "whatever the include filter kept (useful for excluding e.g. "
                "the test harness directory)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "iterations": {
                        "type": "integer",
                        "description": "How many run() calls to profile.",
                    },
                    "include_external": {
                        "type": "boolean",
                        "description": "Include stdlib + third-party entries (default false).",
                    },
                    "exclude_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Additional substrings to drop AFTER the include filter.",
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": [
                            "tottime",
                            "cumtime",
                            "tottime_per_call",
                            "cumtime_per_call",
                        ],
                    },
                    "limit": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            handler=_profile_cprofile,
        ),
        ToolDefinition(
            name="read_lines",
            description=(
                "Read lines start..end (1-based, inclusive; at most "
                f"{source.READ_LINES_MAX}) of a file in the workspace. Use it "
                "for part of a large class or module instead of reading it all."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"},
                },
                "required": ["path", "start", "end"],
                "additionalProperties": False,
            },
            handler=_read_lines,
        ),
        ToolDefinition(
            name="read_source",
            description=(
                "Resolve a dotted qualname to its source code, file, and line "
                f"range. Output is capped at {source.READ_SOURCE_MAX_CHARS:,} "
                "characters; prefer a specific function or method over a whole "
                "class or module."
            ),
            input_schema={
                "type": "object",
                "properties": {"qualname": {"type": "string"}},
                "required": ["qualname"],
                "additionalProperties": False,
            },
            handler=_read_source,
        ),
        ToolDefinition(
            name="edit_file",
            description=(
                "Replace `old_string` with `new_string` in a workspace file. "
                "`old_string` must occur exactly once."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
            handler=_edit_file,
        ),
        ToolDefinition(
            name="write_file",
            description="Create or overwrite a file inside the workspace.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=_write_file,
        ),
        ToolDefinition(
            name="run_python",
            description="Run a short Python snippet via the target venv's Python.",
            input_schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_seconds": {"type": "number"},
                },
                "required": ["code"],
                "additionalProperties": False,
            },
            handler=_run_python,
        ),
        ToolDefinition(
            name="git_diff",
            description="Return the current working-tree diff against HEAD.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_git_diff,
        ),
        ToolDefinition(
            name="git_revert_path",
            description=(
                "Restore one workspace file to its HEAD state, discarding "
                "uncommitted changes to it."
            ),
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=_git_revert_path,
        ),
        ToolDefinition(
            name="git_revert_all",
            description=(
                "Restore every tracked file in the repo to HEAD. Untracked "
                "files (e.g. newly created extractions) are left in place."
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_git_revert_all,
        ),
    ]
