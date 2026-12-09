"""pytest plugin: profile each test's call phase and record how much of it is
spent (as CPU time of this process) in the target package's own code. Loaded by ``spinwright candidates``
with ``-p sw_package_time`` (this directory on PYTHONPATH); runs in the target
venv, so stdlib + pytest only.

Environment:
  SPINWRIGHT_PKGTIME_OUT     JSON-lines output file (required)
  SPINWRIGHT_PKGTIME_REPO    repo root (default: cwd)
  SPINWRIGHT_PKGTIME_CORPUS  corpus dir to exclude (optional)
"""

from __future__ import annotations

import cProfile
import json
import os
import pstats
import time

import pytest
from _sw_pkgtime import is_package_file, package_seconds

_OUT = os.environ.get("SPINWRIGHT_PKGTIME_OUT", "")
_REPO = os.path.abspath(os.environ.get("SPINWRIGHT_PKGTIME_REPO") or os.getcwd())
_CORPUS = os.environ.get("SPINWRIGHT_PKGTIME_CORPUS", "")
_cache: dict[str, bool] = {}


def _is_package(filename: str) -> bool:
    hit = _cache.get(filename)
    if hit is None:
        hit = _cache[filename] = is_package_file(filename, _REPO, _CORPUS)
    return hit


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    # CPU-time timer: time blocked on I/O, locks, sleeps or worker processes
    # inside package calls doesn't count as package time.
    prof = cProfile.Profile(time.process_time)
    start = time.perf_counter()
    try:
        prof.enable()
    except ValueError:  # another profiler is active; record nothing
        yield
        return
    try:
        yield
    finally:
        prof.disable()
        elapsed = time.perf_counter() - start
        if _OUT:
            try:
                pkg = package_seconds(pstats.Stats(prof).stats, _is_package)
            except TypeError:  # nothing was recorded
                pkg = 0.0
            rec = {
                "nodeid": item.nodeid,
                "call_seconds": elapsed,
                "package_seconds": min(pkg, elapsed),
            }
            with open(_OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
