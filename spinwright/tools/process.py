from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def run_python(
    venv_python: Path,
    code: str,
    *,
    cwd: Path,
    timeout_seconds: float = 30.0,
) -> RunResult:
    """Execute ``code`` via the target venv's Python in a fresh subprocess.

    ``cwd`` should be inside the workspace. Stdout/stderr are captured; the
    process is killed on timeout (``timed_out=True`` in the result). Used by
    the LLM to sanity-check imports, import a fresh extraction, etc.
    """
    try:
        proc = subprocess.run(
            [str(venv_python), "-c", code],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as e:
        return RunResult(
            returncode=-1,
            stdout=e.stdout.decode()
            if isinstance(e.stdout, bytes)
            else (e.stdout or ""),
            stderr=e.stderr.decode()
            if isinstance(e.stderr, bytes)
            else (e.stderr or ""),
            timed_out=True,
        )
    return RunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        timed_out=False,
    )


def sanity_check(
    venv_python: Path,
    extraction_path: Path,
    *,
    cwd: Path,
    timeout_seconds: float = 30.0,
) -> tuple[bool, str | None]:
    """Run a harness's setup → run → verify once in the target venv.

    Returns ``(ok, error)``; ``error`` is the stderr/stdout tail on failure.
    Used after extraction and as the optimization worker's ``sanity_check``
    tool."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('_sw_extraction', {str(extraction_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "state = mod.setup()\n"
        "mod.run(state)\n"
        "mod.verify(state)\n"
        "print('SANITY_OK')\n"
    )
    result = run_python(venv_python, code, cwd=cwd, timeout_seconds=timeout_seconds)
    if result.returncode == 0 and "SANITY_OK" in result.stdout:
        return True, None
    err = result.stderr.strip() or result.stdout.strip() or f"rc={result.returncode}"
    return False, err[-4000:]
