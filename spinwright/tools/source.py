from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

from spinwright.tools import drivers


_READ_SOURCE_DRIVER = Path(drivers.__file__).parent / "read_source_driver.py"


def list_tests(
    venv_python: Path, repo_dir: Path, *, pattern: str | None = None
) -> list[str]:
    """Enumerate pytest nodeids in ``repo_dir`` via ``pytest --collect-only -q``.

    Cheap: no test bodies are executed. If ``pattern`` is given, it's passed
    as ``-k`` to pytest.
    """
    cmd = [str(venv_python), "-m", "pytest", "--collect-only", "-q"]
    if pattern:
        cmd.extend(["-k", pattern])
    proc = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True)
    nodeids: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "::" in line and not line.startswith("="):
            nodeids.append(line)
    return nodeids


def get_test_source(repo_dir: Path, nodeid: str) -> dict:
    """Return source slice + metadata for the test identified by ``nodeid``.

    Result shape: {path, source, lineno, end_lineno, decorators, kind}.
    """
    rel_path, *parts = nodeid.split("::")
    if not parts:
        raise ValueError(f"nodeid has no test component: {nodeid!r}")
    parts[-1] = parts[-1].split("[", 1)[0]  # strip parametrize id

    abs_path = (repo_dir / rel_path).resolve()
    if not abs_path.exists():
        raise FileNotFoundError(f"test file not found: {abs_path}")

    source_text = abs_path.read_text()
    tree = ast.parse(source_text, filename=str(abs_path))

    func, class_node = _find_test_node(tree, parts)
    if func is None:
        raise LookupError(f"test {nodeid!r} not found in {abs_path}")

    func_source = ast.get_source_segment(source_text, func) or ""
    decorators = [
        f"@{ast.get_source_segment(source_text, d) or ''}" for d in func.decorator_list
    ]
    return {
        "path": str(abs_path),
        "nodeid": nodeid,
        "kind": "method" if class_node is not None else "function",
        "class_name": class_node.name if class_node is not None else None,
        "lineno": func.lineno,
        "end_lineno": func.end_lineno,
        "decorators": decorators,
        "source": func_source,
    }


def read_source(venv_python: Path, qualname: str) -> dict:
    """Resolve a Python dotted qualname to its source code, via a subprocess
    in the target venv (so the importable namespace matches the test runs)."""
    proc = subprocess.run(
        [str(venv_python), str(_READ_SOURCE_DRIVER), qualname],
        capture_output=True,
        text=True,
    )
    try:
        payload = json.loads(proc.stdout) if proc.stdout else {}
    except json.JSONDecodeError:
        payload = {"error": f"driver produced non-JSON: {proc.stdout!r}"}
    if "error" in payload:
        raise LookupError(payload["error"])
    return payload


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _find_test_node(
    tree: ast.Module, parts: list[str]
) -> tuple[ast.FunctionDef | None, ast.ClassDef | None]:
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == parts[0]:
                return node, None
        return None, None
    if len(parts) == 2:
        class_name, method_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == method_name:
                        return item, node
    return None, None


# ---------------------------------------------------------------------------
# Bounded source reads (for LLM tools)
# ---------------------------------------------------------------------------

# read_source can return a whole large class or module; every later round of
# the conversation re-sends that tool result, so cap it.
READ_SOURCE_MAX_CHARS = 8_000
READ_LINES_MAX = 200


def cap_source(payload: dict, max_chars: int = READ_SOURCE_MAX_CHARS) -> dict:
    """Truncate a ``read_source`` result's ``source`` at a line boundary,
    noting which lines were shown and how to read the rest."""
    src = payload.get("source", "")
    if len(src) <= max_chars:
        return payload
    lines = src.splitlines(keepends=True)
    shown, size = [], 0
    for line in lines:
        if size + len(line) > max_chars:
            break
        shown.append(line)
        size += len(line)
    first = payload.get("lineno", 1)
    last_shown = first + len(shown) - 1
    out = dict(payload)
    out["source"] = "".join(shown)
    out["truncated"] = True
    out["total_lines"] = len(lines)
    out["hint"] = (
        f"Showing lines {first}-{last_shown} of {first}-{first + len(lines) - 1} "
        f"in {payload.get('path')}. Read only what you need: read_source a "
        "specific method (pkg.mod.Class.method), or read_lines(path, start, end)."
    )
    return out


def read_lines(
    workspace_root: Path,
    path: str,
    start: int,
    end: int,
    *,
    max_lines: int = READ_LINES_MAX,
) -> dict:
    """Return lines ``start``..``end`` (1-based, inclusive) of a file inside
    the workspace (target repo or its venv), at most ``max_lines`` lines."""
    from spinwright.tools.edit import _resolve_within

    abs_path = _resolve_within(workspace_root, path)
    all_lines = abs_path.read_text().splitlines(keepends=True)
    start = max(1, int(start))
    end = min(len(all_lines), int(end), start + max_lines - 1)
    return {
        "path": str(abs_path),
        "start": start,
        "end": end,
        "total_lines": len(all_lines),
        "text": "".join(all_lines[start - 1 : end]),
    }
