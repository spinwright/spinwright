"""Freeze a new benchmark suite from a prepped workspace.

The workspace's code must be the unchanged target code (its newest
non-spinwright commit, with no spinwright code patches on top); only the
extraction harnesses in the corpus dir may differ. Each named test's harness
is validated there (sanity check, and at least ``min_run_seconds`` per
``run()`` call) and copied, with its NOTES, into ``<suite_dir>/harnesses/``;
``suite.toml`` pins the target to that commit.

``add_cases`` appends to an existing accumulating suite instead: the new
cases pin the workspace's unchanged commit when it differs from the suite's
(see ``suite.py``).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from spinwright import config as cfg_mod
from spinwright.extraction import extract as extract_mod
from spinwright.optimization import reference as reference_mod
from spinwright.repo import venv as venv_mod
from spinwright.repo import workspace as workspace_mod
from spinwright.tools import process

from .suite import SUITE_FILE, SuiteError, load


def _toml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_list(xs) -> str:
    return "[" + ", ".join(_toml_str(x) for x in xs) + "]"


def case_id(nodeid: str) -> str:
    """Short case id: the test function name (``…::test_pivot_core_b`` →
    ``pivot_core_b``)."""
    name = nodeid.split("::")[-1].split("[")[0]
    return name.removeprefix("test_") or name


def freeze(workspace: Path, suite_dir: Path, **kwargs) -> Path:
    """Build the suite in ``suite_dir``; on any failure, remove what was
    written so a half-frozen suite is never left behind."""
    existed = suite_dir.exists()
    try:
        return _freeze(workspace, suite_dir, **kwargs)
    except BaseException:
        if suite_dir.exists() and not existed:
            shutil.rmtree(suite_dir, ignore_errors=True)
        elif (suite_dir / "harnesses").exists():
            shutil.rmtree(suite_dir / "harnesses", ignore_errors=True)
            (suite_dir / SUITE_FILE).unlink(missing_ok=True)
        raise


def _freeze(
    workspace: Path,
    suite_dir: Path,
    *,
    name: str,
    nodeids: list[str],
    repo_url: str | None = None,
    python: str = "",
    requirements: tuple[str, ...] = (),
    extras: tuple[str, ...] = (),
    config_toml: str = "",
    corpus_dir: str = cfg_mod.CorpusConfig().dir,
    min_run_seconds: float = cfg_mod.MeasurementConfig().min_run_seconds,
    emit: Callable[[str], None] = lambda _m: None,
) -> Path:
    ws = workspace_mod.reuse(workspace)
    repo = ws.repo_dir
    commit = reference_mod.unchanged_commit(repo)
    if commit is None:
        raise SuiteError(f"{repo}: no non-spinwright commit found")
    if reference_mod.code_changed_since(repo, commit, corpus_dir=corpus_dir):
        raise SuiteError(
            f"{repo} has code changes on top of {commit[:12]} beyond the "
            f"{corpus_dir}/ harnesses; reset it to the unchanged code first"
        )
    if repo_url is None:
        r = subprocess.run(
            ["git", "-C", str(repo), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
        )
        repo_url = r.stdout.strip()
        if r.returncode != 0 or not repo_url or Path(repo_url).exists():
            raise SuiteError(
                "the workspace's origin is missing or a local path; pass the "
                "public clone URL with --repo"
            )
    if suite_dir.exists() and any(suite_dir.iterdir()):
        raise SuiteError(
            f"{suite_dir} exists and is not empty; suites are never edited in "
            "place, pick a new name"
        )

    harness_dir = suite_dir / "harnesses"
    harness_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    ids: set[str] = set()
    for nodeid in nodeids:
        harness = _copy_validated(
            ws, commit, nodeid, harness_dir, corpus_dir, min_run_seconds, emit
        )
        cases.append((_unique_id(nodeid, ids), nodeid, harness))

    lines = [
        f"name = {_toml_str(name)}",
        f"repo = {_toml_str(repo_url)}",
        f"commit = {_toml_str(commit)}  # the changeset this suite is defined against",
    ]
    if python:
        lines.append(f"python = {_toml_str(python)}")
    lines.append(f"requirements = {_toml_list(requirements)}")
    lines.append(f"extras = {_toml_list(extras)}")
    lines.append("")
    if config_toml.strip():
        lines.append(config_toml.strip())
        lines.append("")
    for cid, nodeid, harness in cases:
        lines += _case_lines(cid, nodeid, harness)
    (suite_dir / SUITE_FILE).write_text("\n".join(lines))
    load(suite_dir)  # validate what we wrote
    return suite_dir


def add_cases(
    workspace: Path,
    suite_dir: Path,
    *,
    nodeids: list[str],
    corpus_dir: str = cfg_mod.CorpusConfig().dir,
    min_run_seconds: float = cfg_mod.MeasurementConfig().min_run_seconds,
    note: str = "",
    emit: Callable[[str], None] = lambda _m: None,
) -> list[str]:
    """Append cases to an existing (accumulating) suite. Each case pins the
    workspace's unchanged commit when it differs from the suite commit.
    Existing cases and harnesses are never touched; on failure suite.toml and
    the harness dir are restored. Returns the new case ids."""
    suite = load(suite_dir)
    ws = workspace_mod.reuse(workspace)
    repo = ws.repo_dir
    commit = reference_mod.unchanged_commit(repo)
    if commit is None:
        raise SuiteError(f"{repo}: no non-spinwright commit found")
    if reference_mod.code_changed_since(repo, commit, corpus_dir=corpus_dir):
        raise SuiteError(
            f"{repo} has code changes on top of {commit[:12]} beyond the "
            f"{corpus_dir}/ harnesses; prep the find's extraction commit (or "
            "reset to the unchanged code) first"
        )
    for nodeid in nodeids:
        for c in suite.cases:
            if c.nodeid == nodeid and suite.commit_for(c) == commit:
                raise SuiteError(
                    f"{suite.name} already has {nodeid} at {commit[:12]} (case {c.id})"
                )
    toml_path = suite_dir / SUITE_FILE
    original = toml_path.read_text()
    harness_dir = suite_dir / "harnesses"
    written: list[Path] = []
    ids = {c.id for c in suite.cases}
    lines: list[str] = []
    new_ids: list[str] = []
    try:
        for nodeid in nodeids:
            before = set(harness_dir.iterdir())
            harness = _copy_validated(
                ws,
                commit,
                nodeid,
                harness_dir,
                corpus_dir,
                min_run_seconds,
                emit,
                suffix=commit[:12],
            )
            written += [p for p in harness_dir.iterdir() if p not in before]
            cid = _unique_id(nodeid, ids)
            new_ids.append(cid)
            if note:
                lines.append(f"# {note}")
            lines += _case_lines(
                cid, nodeid, harness, commit=commit if commit != suite.commit else ""
            )
        text = original.rstrip("\n") + "\n\n" + "\n".join(lines)
        toml_path.write_text(text)
        load(suite_dir)
    except BaseException:
        toml_path.write_text(original)
        for p in written:
            p.unlink(missing_ok=True)
        raise
    return new_ids


def _unique_id(nodeid: str, ids: set[str]) -> str:
    cid = case_id(nodeid)
    while cid in ids:
        cid += "_"
    ids.add(cid)
    return cid


def _case_lines(cid: str, nodeid: str, harness: str, *, commit: str = "") -> list[str]:
    lines = ["[[case]]", f"id = {_toml_str(cid)}", f"nodeid = {_toml_str(nodeid)}"]
    if commit:
        lines.append(f"commit = {_toml_str(commit)}")
    lines += [
        f"harness = {_toml_str(harness)}",
        f"regression = {_toml_list([nodeid.split('::')[0]])}",
        "",
    ]
    return lines


def _copy_validated(
    ws,
    commit: str,
    nodeid: str,
    harness_dir: Path,
    corpus_dir: str,
    min_run_seconds: float,
    emit: Callable[[str], None],
    *,
    suffix: str = "",
) -> str:
    """Validate the workspace's harness for ``nodeid`` and copy it (and its
    NOTES) into ``harness_dir``. When the name is taken (the same test frozen
    at another commit), ``__<suffix>`` is appended. Returns the suite-relative
    harness path."""
    repo = ws.repo_dir
    stem = extract_mod.sanitize_test_id(nodeid)
    src = repo / corpus_dir / f"{stem}.py"
    if not src.exists():
        raise SuiteError(f"no harness for {nodeid} ({src}); extract it first")
    emit(f"validating {src.name}")
    ok, err = process.sanity_check(venv_mod.python_executable(ws), src, cwd=repo)
    if not ok:
        raise SuiteError(f"{src.name} fails its sanity check at {commit[:12]}: {err}")
    per_run = extract_mod._time_run(ws, src)
    if per_run is None or per_run < min_run_seconds:
        raise SuiteError(
            f"{src.name}: run() takes {per_run!r} s, below the minimum "
            f"{min_run_seconds} s"
        )
    dest_stem = stem
    if (harness_dir / f"{stem}.py").exists():
        if not suffix:
            raise SuiteError(f"{stem}.py already in {harness_dir}")
        dest_stem = f"{stem}__{suffix}"
    shutil.copyfile(src, harness_dir / f"{dest_stem}.py")
    notes = src.with_name(f"{stem}.NOTES.md")
    if notes.exists():
        shutil.copyfile(notes, harness_dir / f"{dest_stem}.NOTES.md")
    return f"harnesses/{dest_stem}.py"
