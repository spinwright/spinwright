from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from spinwright.repo.workspace import Workspace


def python_executable(ws: Workspace) -> Path:
    return ws.venv_dir / "bin" / "python"


def pip_executable(ws: Workspace) -> Path:
    return ws.venv_dir / "bin" / "pip"


# Profilers used by the supervisor's analysis tools, installed into every
# target venv by ``prep`` (and lazily, by ``ensure_packages``, into
# workspaces created before they were added). Pinned to the versions the
# drivers were written against.
ANALYSIS_PACKAGES: dict[str, str] = {
    "line_profiler": "line_profiler==5.1.0",
    "pyinstrument": "pyinstrument==5.1.4",
}

_ensured: dict[tuple[str, str], str | None] = {}


def ensure_packages(venv_python: Path, modules: tuple[str, ...]) -> str | None:
    """Make sure each import name in ``modules`` is importable in the target
    venv, pip-installing its pinned spec from ``ANALYSIS_PACKAGES`` if not.
    Returns None on success, else an error message. Results are cached per
    process."""
    for module in modules:
        key = (str(venv_python), module)
        if key not in _ensured:
            _ensured[key] = _ensure_one(venv_python, module)
        if _ensured[key] is not None:
            return _ensured[key]
    return None


def _ensure_one(venv_python: Path, module: str) -> str | None:
    probe = subprocess.run(
        [str(venv_python), "-c", f"import {module}"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return None
    spec = ANALYSIS_PACKAGES.get(module, module)
    # Only ever install into a virtual environment (a workspace venv), never
    # into a system / base interpreter.
    is_venv = subprocess.run(
        [str(venv_python), "-c", "import sys; print(sys.prefix != sys.base_prefix)"],
        capture_output=True,
        text=True,
    )
    if is_venv.stdout.strip() != "True":
        return (
            f"{module} is not installed and {venv_python} is not a virtual "
            "environment, so it won't be installed automatically"
        )
    proc = subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-q", spec],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip()[-500:]
        return f"could not install {spec} into the target venv: {tail}"
    return None


def create(ws: Workspace) -> None:
    subprocess.run(
        [sys.executable, "-m", "venv", str(ws.venv_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [str(python_executable(ws)), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
        capture_output=True,
        text=True,
    )


def install_target(
    ws: Workspace,
    extras: tuple[str, ...] = (),
    extra_packages: tuple[str, ...] = ("pytest", *ANALYSIS_PACKAGES.values()),
    requirements_files: tuple[str, ...] = (),
) -> None:
    """Install the cloned target editable, plus optional extras, requirements
    files, and standalone packages.

    ``requirements_files`` are paths relative to the workspace's repo dir.
    Each is passed to ``pip install -r`` after the editable install so it can
    override versions from ``[project.optional-dependencies]`` if needed.
    Missing files raise ``FileNotFoundError`` before pip is invoked.
    """
    target = "." if not extras else f".[{','.join(extras)}]"
    subprocess.run(
        [str(pip_executable(ws)), "install", "-e", target],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ws.repo_dir),
    )
    for rel in requirements_files:
        path = ws.repo_dir / rel
        if not path.exists():
            raise FileNotFoundError(
                f"requirements file {rel!r} not found under {ws.repo_dir}"
            )
        subprocess.run(
            [str(pip_executable(ws)), "install", "-r", str(path)],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(ws.repo_dir),
        )
    if extra_packages:
        subprocess.run(
            [str(pip_executable(ws)), "install", *extra_packages],
            check=True,
            capture_output=True,
            text=True,
        )
