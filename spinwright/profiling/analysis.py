"""Deeper analysis for the optimization supervisor, beyond cProfile.

* ``line_profile``: per-line hot spots inside one function (line_profiler).
* ``call_graph``: callers and callees of one function (cProfile data).
* ``sampling_profile``: a low-overhead wall-time call tree (pyinstrument),
  which corrects cProfile's per-call overhead bias and attributes C/NumPy
  time to the calling Python line.

Each runs a driver in the target venv and returns a JSON-able dict; failures
(unresolvable qualname, missing package that can't be installed, driver
crash) come back as ``{"error": ...}`` rather than raising, since these feed
LLM tools and the focus brief.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from spinwright.measurement.runner import DriverError, run_driver
from spinwright.profiling import drivers
from spinwright.repo import venv as venv_mod

_DRIVERS = Path(drivers.__file__).parent

LINE_PROFILE_MAX_LINES = 40
CALL_GRAPH_LIMIT = 10
SAMPLING_MAX_CHARS = 6_000


def line_profile(
    venv_python: Path,
    extraction_path: Path,
    qualname: str,
    *,
    cwd: Path,
    iterations: int = 50,
    max_lines: int = LINE_PROFILE_MAX_LINES,
    source_chars: int = 0,
    timeout_seconds: float = 180.0,
) -> dict:
    """``qualname`` may also be a ``file:line:funcname`` location. With
    ``source_chars`` > 0 the result includes the function's source."""
    err = venv_mod.ensure_packages(venv_python, ("line_profiler",))
    if err:
        return {"error": err}
    return _run(
        "line_profile_driver.py",
        venv_python,
        [
            str(extraction_path),
            qualname,
            str(iterations),
            str(max_lines),
            str(source_chars),
        ],
        cwd=cwd,
        timeout_seconds=timeout_seconds,
    )


def call_graph(
    venv_python: Path,
    extraction_path: Path,
    target: str,
    *,
    cwd: Path,
    iterations: int = 200,
    limit: int = CALL_GRAPH_LIMIT,
    timeout_seconds: float = 180.0,
) -> dict:
    """``target`` is a dotted qualname or a ``file:line:funcname`` key."""
    return _run(
        "call_graph_driver.py",
        venv_python,
        [str(extraction_path), target, str(iterations), str(limit)],
        cwd=cwd,
        timeout_seconds=timeout_seconds,
    )


def sampling_profile(
    venv_python: Path,
    extraction_path: Path,
    *,
    cwd: Path,
    seconds: float = 2.0,
    interval: float = 0.0005,
    max_chars: int = SAMPLING_MAX_CHARS,
    timeout_seconds: float = 180.0,
) -> dict:
    err = venv_mod.ensure_packages(venv_python, ("pyinstrument",))
    if err:
        return {"error": err}
    return _run(
        "sampling_driver.py",
        venv_python,
        [str(extraction_path), str(seconds), str(interval), str(max_chars)],
        cwd=cwd,
        timeout_seconds=timeout_seconds,
    )


def _run(
    driver: str,
    venv_python: Path,
    args: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
) -> dict:
    try:
        return run_driver(
            venv_python,
            _DRIVERS / driver,
            args,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
        )
    except DriverError as e:
        tail = (e.stderr or e.stdout or "")[-1500:]
        return {"error": f"{driver} failed (rc={e.returncode}): {tail}"}
    except subprocess.TimeoutExpired:
        return {"error": f"{driver} timed out after {timeout_seconds:.0f}s"}
