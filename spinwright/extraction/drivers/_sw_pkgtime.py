"""Package-time accounting shared by the selection plugin (which runs inside
the target venv) and spinwright itself. Keep it stdlib-only.

"Package code" is a source file under the target repo that is not a test file,
not installed into a site-packages dir and not a spinwright harness. Time spent
in a test is attributed to the package when it is spent inside a call into
package code made from outside it (the test, a helper, pytest): the cumulative
time of every such entry call, so C functions and third-party code the package
calls count too. The plugin profiles with a CPU-time timer and divides by
wall time, so waiting (I/O, sleeps, worker processes) lowers the share.
"""

from __future__ import annotations

import os

_TEST_DIRS = frozenset({"test", "tests", "testing"})


def is_package_file(filename: str, repo_dir: str, corpus_dir: str = "") -> bool:
    """``repo_dir`` / ``corpus_dir`` are absolute paths; ``filename`` is a code
    object's file name (relative names are taken relative to the cwd)."""
    if not filename.endswith(".py"):
        return False  # builtins ("~"), "<string>", extension modules
    path = os.path.normcase(os.path.abspath(filename))
    root = os.path.normcase(os.path.abspath(repo_dir))
    if not path.startswith(root + os.sep):
        return False
    if corpus_dir:
        corpus = os.path.normcase(os.path.abspath(corpus_dir))
        if path.startswith(corpus + os.sep):
            return False
    parts = path[len(root) + 1 :].split(os.sep)
    if any(p in ("site-packages", "dist-packages") or p.startswith(".") for p in parts):
        return False
    if any(p in _TEST_DIRS for p in parts[:-1]):
        return False
    name = parts[-1]
    if name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py"):
        return False
    return True


def package_seconds(stats: dict, is_package) -> float:
    """Sum the cumulative time of calls into package code from non-package
    callers. ``stats`` is ``pstats.Stats(...).stats``: ``{(file, line, name):
    (cc, nc, tt, ct, callers)}`` with ``callers`` mapping a caller key to
    ``(cc, nc, tt, ct)``."""
    total = 0.0
    for (filename, _line, _name), (_cc, _nc, _tt, _ct, callers) in stats.items():
        if not is_package(filename):
            continue
        for caller, vals in callers.items():
            if not is_package(caller[0]):
                total += vals[3]
    return total
