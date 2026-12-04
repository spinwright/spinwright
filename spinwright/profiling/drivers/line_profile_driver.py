"""Run inside the target venv. Line-profiles one function while calling the
extraction's run(state) N times; emits JSON.

Usage:
    python line_profile_driver.py <extraction_path> <target> <iterations> <max_lines> [<source_chars> [<budget_seconds>]]

``iterations`` is a maximum: with ``budget_seconds`` > 0 the count is cut to
what fits in that budget (see ``_sw_common.budget_iterations``).

With ``source_chars`` > 0 the payload also carries the function's source
(truncated to that many characters).

``target`` is a dotted qualname or a ``file:line:funcname`` location.
"""

from __future__ import annotations

import inspect
import json
import linecache
import sys
import traceback

import _sw_common


def main() -> int:
    extraction_path, qualname = sys.argv[1], sys.argv[2]
    iterations, max_lines = int(sys.argv[3]), int(sys.argv[4])
    source_chars = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    budget = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    _sw_common.setup_path()
    try:
        from line_profiler import LineProfiler

        mod = _sw_common.load_extraction(extraction_path)
        func = _sw_common.resolve_function(qualname)
        state = mod.setup()
        iterations = _sw_common.budget_iterations(
            mod.run, state, max_iterations=iterations, budget_seconds=budget
        )
        lp = LineProfiler(func)
        lp.enable_by_count()
        try:
            for _ in range(iterations):
                mod.run(state)
        finally:
            lp.disable_by_count()
        stats = lp.get_stats()
        code = func.__code__
        timings = []
        for (filename, first_lineno, _name), entries in stats.timings.items():
            if filename == code.co_filename and first_lineno == code.co_firstlineno:
                timings = entries
                break
        total = sum(t for _, _, t in timings) or 1
        lines = [
            {
                "line": lineno,
                "hits": hits,
                "time_seconds": round(t * stats.unit, 6),
                "per_hit_us": round((t * stats.unit / hits) * 1e6, 3) if hits else 0.0,
                "percent": round(100.0 * t / total, 1),
                "source": linecache.getline(code.co_filename, lineno).rstrip(),
            }
            for lineno, hits, t in timings
            if hits
        ]
        # Keep the most expensive lines, presented in source order.
        kept = sorted(
            sorted(lines, key=lambda r: r["time_seconds"], reverse=True)[:max_lines],
            key=lambda r: r["line"],
        )
        payload = {
            "qualname": _sw_common.full_qualname(func),
            "file": _sw_common.short_path(code.co_filename),
            "first_line": code.co_firstlineno,
            "iterations": iterations,
            "total_seconds": round(total * stats.unit, 6) if timings else 0.0,
            "lines_with_hits": len(lines),
            "lines": kept,
        }
        if source_chars > 0:
            src = inspect.getsource(func)
            payload["function_source"] = src[:source_chars]
            payload["source_truncated"] = len(src) > source_chars
        if not timings:
            payload["note"] = (
                "the function was never called during run(); check the qualname"
            )
    except Exception:
        payload = {"error": traceback.format_exc(limit=3)}
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
