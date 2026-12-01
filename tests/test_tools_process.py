from __future__ import annotations

import sys
from pathlib import Path

from spinwright.tools import process


PY = Path(sys.executable)


def test_run_python_captures_stdout(tmp_path: Path):
    res = process.run_python(PY, "print('hello')", cwd=tmp_path)
    assert res.returncode == 0
    assert res.stdout.strip() == "hello"
    assert res.timed_out is False


def test_run_python_reports_nonzero_exit(tmp_path: Path):
    res = process.run_python(PY, "import sys; sys.exit(3)", cwd=tmp_path)
    assert res.returncode == 3
    assert res.timed_out is False


def test_run_python_captures_stderr(tmp_path: Path):
    res = process.run_python(PY, "raise ValueError('boom')", cwd=tmp_path)
    assert res.returncode != 0
    assert "ValueError" in res.stderr
    assert "boom" in res.stderr


def test_run_python_times_out(tmp_path: Path):
    res = process.run_python(
        PY, "import time; time.sleep(5)", cwd=tmp_path, timeout_seconds=0.5
    )
    assert res.timed_out is True
    assert res.returncode == -1


def test_run_python_inherits_cwd(tmp_path: Path):
    res = process.run_python(PY, "import os; print(os.getcwd())", cwd=tmp_path)
    assert res.returncode == 0
    assert str(tmp_path.resolve()) in res.stdout


def test_sanity_check_passes_and_reports_failures(tmp_path: Path):
    good = tmp_path / "good.py"
    good.write_text(
        "def setup():\n    return {}\n"
        "def run(state):\n    state['x'] = 1\n"
        "def verify(state):\n    assert state['x'] == 1\n"
    )
    assert process.sanity_check(PY, good, cwd=tmp_path) == (True, None)
    bad = tmp_path / "bad.py"
    bad.write_text(
        "def setup():\n    return {}\n"
        "def run(state):\n    pass\n"
        "def verify(state):\n    assert False, 'nope'\n"
    )
    ok, err = process.sanity_check(PY, bad, cwd=tmp_path)
    assert not ok
    assert "AssertionError" in err and "nope" in err


def test_worker_tools_include_sanity_check_bound_to_the_harness(tmp_path: Path):
    from spinwright.tools import registry

    harness = tmp_path / "h.py"
    harness.write_text(
        "def setup():\n    return {}\n"
        "def run(state):\n    pass\n"
        "def verify(state):\n    pass\n"
    )
    tools = {
        t.name: t
        for t in registry.build_worker_tools(
            workspace_root=tmp_path,
            repo_dir=tmp_path,
            venv_python=PY,
            extraction_path=harness,
        )
    }
    assert tools["sanity_check"].handler({}) == {"passed": True, "error": None}
