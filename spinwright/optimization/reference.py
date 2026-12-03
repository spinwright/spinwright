"""The gate's reference point: the unchanged code.

A patch is judged against the code as it was before spinwright changed it,
not against the state just before the patch. So stacked patches count
together: e.g. one at -17% on top of an accepted one at -21%.

The unchanged code is the newest commit not made by spinwright (all its
commits use ``SPINWRIGHT_EMAIL``): in CI, the checked-out commit; in a
workspace reused across runs, the commit below all accepted patches,
extraction commits and reverts. When HEAD has code changes since then,
``measure_unchanged`` measures the extraction on a temporary ``git
worktree`` of it.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from spinwright.measurement.types import CallgrindResult, WalltimeResult

if TYPE_CHECKING:
    from spinwright.config import Config
    from spinwright.repo.workspace import Workspace


@dataclass(frozen=True)
class Reference:
    walltime: WalltimeResult
    callgrind: CallgrindResult | None
    label: str  # e.g. "unchanged code (1a2b3c4d5e6f)"


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args], capture_output=True, text=True
    )


SPINWRIGHT_EMAIL = "spinwright@localhost"
_MAX_WALK = 1_000


def unchanged_commit(repo_dir: Path) -> str | None:
    """The newest commit on HEAD's first-parent history not authored by
    spinwright, or None if there is none within ``_MAX_WALK`` commits."""
    r = _git(
        repo_dir,
        "log",
        "--first-parent",
        f"--max-count={_MAX_WALK}",
        "--format=%H %ae",
        "HEAD",
    )
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        sha, _, email = line.partition(" ")
        if email != SPINWRIGHT_EMAIL:
            return sha
    return None


def code_changed_since(repo_dir: Path, sha: str, *, corpus_dir: str) -> bool:
    """True if HEAD differs from ``sha`` outside the corpus dir (extraction
    harnesses and notes don't count as code changes)."""
    r = _git(
        repo_dir, "diff", "--quiet", sha, "HEAD", "--", ".", f":(exclude){corpus_dir}"
    )
    return r.returncode == 1


def measure_unchanged(
    ws: "Workspace",
    extraction_path: Path,
    config: "Config",
    *,
    on_progress: Callable[[str], None] | None = None,
) -> Reference | None:
    """Measure the extraction on the base commit, or None when HEAD has no
    code changes since it (the attempt's own baseline is then the unchanged
    code) or the measurement fails (the caller falls back to that baseline;
    the reason is reported through ``on_progress``)."""
    from spinwright.optimization.optimize import _dual_measure  # import cycle
    from spinwright.repo import venv as venv_mod

    emit = on_progress or (lambda _msg: None)
    corpus_dir = config.corpus.dir
    base = unchanged_commit(ws.repo_dir)
    if base is None or not code_changed_since(ws.repo_dir, base, corpus_dir=corpus_dir):
        return None
    short = base[:12]
    emit(f"measuring the unchanged code ({short}) for the gate…")
    tmp = Path(tempfile.mkdtemp(prefix="spinwright-ref-"))
    tree = tmp / "repo"
    try:
        r = _git(ws.repo_dir, "worktree", "add", "--detach", str(tree), base)
        if r.returncode != 0:
            emit(f"could not check out the unchanged code: {r.stderr.strip()}")
            return None
        # The harness (and any corpus helpers) may postdate the base commit.
        corpus = ws.repo_dir / corpus_dir
        if corpus.is_dir():
            shutil.copytree(corpus, tree / corpus_dir, dirs_exist_ok=True)
        rel = extraction_path.resolve().relative_to(ws.repo_dir.resolve())
        try:
            wt, vr, cg, _ = _dual_measure(
                venv_mod.python_executable(ws),
                tree / rel,
                repeats=config.measurement.walltime_repeats,
                cwd=tree,
                config=config,
            )
        except Exception as e:  # driver crash on old code: fall back
            emit(f"measuring the unchanged code failed: {e}")
            return None
        if not vr.passed:
            emit("verify() failed on the unchanged code; gating on the current state")
            return None
        return Reference(walltime=wt, callgrind=cg, label=f"unchanged code ({short})")
    finally:
        _git(ws.repo_dir, "worktree", "remove", "--force", str(tree))
        shutil.rmtree(tmp, ignore_errors=True)
