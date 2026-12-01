"""Run inside the target venv. Profiles run(state) under cProfile and reports
the callers and callees of one function; emits JSON.

Usage:
    python call_graph_driver.py <extraction_path> <target> <iterations> <limit>

``target`` is either a dotted qualname or an explicit ``file:line:funcname``
key (as used for cProfile focus entries whose qualname is unknown).
"""

from __future__ import annotations

import cProfile
import json
import pstats
import sys
import traceback

import _sw_common


def _target_key(target: str):
    loc = _sw_common.parse_location(target)
    if loc is not None:
        return loc
    code = _sw_common.resolve_function(target).__code__
    return (code.co_filename, code.co_firstlineno, code.co_name)


def _label(key) -> str:
    filename, lineno, funcname = key
    if filename == "~":  # builtins / C functions
        return funcname
    return f"{funcname} ({_sw_common.short_path(filename)}:{lineno})"


def main() -> int:
    extraction_path, target = sys.argv[1], sys.argv[2]
    iterations, limit = int(sys.argv[3]), int(sys.argv[4])
    _sw_common.setup_path()
    try:
        mod = _sw_common.load_extraction(extraction_path)
        key = _target_key(target)
        state = mod.setup()
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(iterations):
            mod.run(state)
        profiler.disable()
        stats = pstats.Stats(profiler)
        if key not in stats.stats:
            raise LookupError(f"{_label(key)} was not called during run()")
        cc, nc, tt, ct, callers = stats.stats[key]
        stats.calc_callees()  # builds stats.all_callees (lazy in pstats)
        caller_rows = [
            {"function": _label(k), "calls": v[1], "cumtime": round(v[3], 6)}
            for k, v in callers.items()
        ]
        caller_rows.sort(key=lambda r: r["calls"], reverse=True)
        callee_rows = [
            {
                "function": _label(k),
                "calls": v[1],
                "tottime": round(v[2], 6),
                "cumtime": round(v[3], 6),
                # For descending into a callee: its exact location, and
                # whether it's target-package code (vs stdlib/NumPy/C).
                "location": f"{k[0]}:{k[1]}:{k[2]}",
                "in_repo": k[0] != "~" and _sw_common.in_repo(k[0]),
            }
            for k, v in stats.all_callees.get(key, {}).items()
        ]
        callee_rows.sort(key=lambda r: r["cumtime"], reverse=True)
        try:
            func = _sw_common.find_function_at(*key)
            qualname = _sw_common.full_qualname(func)
            short = func.__qualname__  # e.g. "Acc.compute"
        except Exception:
            qualname, short = None, key[2]
        payload = {
            "function": _label(key),
            "target": {
                "file": key[0],
                "line": key[1],
                "name": key[2],
                "qualname": qualname,
                "short": short,
            },
            "iterations": iterations,
            "calls": nc,
            "tottime": round(tt, 6),
            "cumtime": round(ct, 6),
            "callers": caller_rows[:limit],
            "callees": callee_rows[:limit],
        }
    except Exception:
        payload = {"error": traceback.format_exc(limit=3)}
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
