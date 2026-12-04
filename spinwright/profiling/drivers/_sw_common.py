"""Helpers shared by the profiling drivers. Runs inside the target venv.

Drivers are run as ``python <driver>.py``, which puts this directory on
``sys.path``, so they import this module as ``_sw_common``. Keep it
stdlib-only.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import inspect
import os
import sys


def setup_path() -> None:
    """Make the working directory importable so ``from target_pkg import ...``
    in the extraction resolves the in-repo package."""
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())


def load_extraction(path: str):
    spec = importlib.util.spec_from_file_location("_sw_extraction", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create import spec for {path!r}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve(qualname: str):
    """Resolve ``pkg.mod.func`` / ``pkg.mod.Class.method`` to an object by
    importing the longest importable module prefix and walking the rest with
    getattr (same approach as tools/drivers/read_source_driver.py)."""
    parts = qualname.split(".")
    for i in range(len(parts), 0, -1):
        mod_name = ".".join(parts[:i])
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        obj = mod
        try:
            for part in parts[i:]:
                # getattr_static avoids triggering descriptors (properties)
                # so we can unwrap them below.
                obj = inspect.getattr_static(obj, part)
        except AttributeError:
            continue
        return obj
    raise LookupError(f"could not resolve {qualname!r}")


def parse_location(target: str):
    """``file:line:funcname`` → (file, line, funcname), else None. Split from
    the right since paths may contain ':'."""
    pieces = target.rsplit(":", 2)
    if len(pieces) == 3 and pieces[1].isdigit():
        return pieces[0], int(pieces[1]), pieces[2]
    return None


def find_function_at(filename: str, lineno: int, funcname: str):
    """Find the live function object whose code starts at ``filename:lineno``
    with name ``funcname`` (methods and nested functions included). The
    target module must already be imported."""
    # Tool output shows short paths (repo-relative, or from site-packages/
    # onward), so a relative ``filename`` matches as a path suffix.
    suffix = None if os.path.isabs(filename) else os.sep + filename.lstrip(os.sep)
    for obj in gc.get_objects():
        if inspect.isfunction(obj):
            code = obj.__code__
            if (
                code.co_firstlineno == lineno
                and code.co_name == funcname
                and (
                    code.co_filename == filename
                    or (suffix is not None and code.co_filename.endswith(suffix))
                )
            ):
                return obj
    raise LookupError(f"no loaded function {funcname} at {filename}:{lineno}")


def resolve_function(target: str):
    """Resolve a dotted qualname or a ``file:line:funcname`` location to a
    plain Python function (unwrapping properties, staticmethod/classmethod
    and decorators). Raises TypeError for objects without Python bytecode
    (builtins, C functions, classes)."""
    loc = parse_location(target)
    if loc is not None:
        return find_function_at(*loc)
    qualname = target
    obj = resolve(qualname)
    if isinstance(obj, property):
        obj = obj.fget
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    obj = inspect.unwrap(obj)
    if not inspect.isfunction(obj):
        raise TypeError(
            f"{qualname!r} is a {type(obj).__name__}, not a Python function "
            "(builtins, C functions and classes can't be line-profiled)"
        )
    return obj


def short_path(path: str) -> str:
    """Compact a source path for LLM-facing output: relative to the working
    directory (the target repo) when inside it, else from ``site-packages/``
    or the stdlib directory onward."""
    cwd = os.getcwd().rstrip(os.sep) + os.sep
    if path.startswith(cwd):
        return path[len(cwd) :]
    marker = "site-packages" + os.sep
    if marker in path:
        return path.split(marker, 1)[1]
    stdlib = os.path.dirname(os.__file__) + os.sep
    if path.startswith(stdlib):
        return "<stdlib>/" + path[len(stdlib) :]
    return path


def full_qualname(func) -> str:
    """``module.Class.method`` for a function object (exact, unlike guesses
    derived from a file path)."""
    return f"{func.__module__}.{func.__qualname__}"


def in_repo(path: str) -> bool:
    """True if ``path`` is under the working directory (the target repo)."""
    cwd = os.getcwd().rstrip(os.sep) + os.sep
    return path.startswith(cwd)


def pstats_key(target: str):
    """The pstats ``(file, line, funcname)`` key for a dotted qualname or an
    explicit ``file:line:funcname`` location."""
    loc = parse_location(target)
    if loc is not None and os.path.isabs(loc[0]):
        return loc
    # Relative locations (as printed by the tools) resolve to the live
    # function to get the absolute filename pstats uses.
    code = resolve_function(target).__code__
    return (code.co_filename, code.co_firstlineno, code.co_name)


def pstats_label(key) -> str:
    """``funcname (short/path.py:LINE)``; builtins / C functions (file ``~``)
    are just their name."""
    filename, lineno, funcname = key
    if filename == "~":
        return funcname
    return f"{funcname} ({short_path(filename)}:{lineno})"


def budget_iterations(
    run, state, *, max_iterations: int, budget_seconds: float, min_iterations: int = 3
) -> int:
    """How many ``run(state)`` calls fit in ``budget_seconds`` (unprofiled),
    clamped to [min_iterations, max_iterations]. Times one warm-up call, so
    profiling cost stays bounded now that harnesses take 1-20+ ms per call.
    A non-positive budget returns ``max_iterations`` (fixed count)."""
    if budget_seconds <= 0:
        return max_iterations
    import time

    t0 = time.perf_counter()
    run(state)
    one = max(time.perf_counter() - t0, 1e-7)
    n = int(budget_seconds / one)
    return max(min_iterations, min(max_iterations, n))
