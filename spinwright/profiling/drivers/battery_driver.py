"""Run inside the target venv. The cProfile part of the analysis battery: ONE
cProfile run of run(state) gives the focus descent, the call tree below the
final focus, and a whole-run table of the hottest functions (for before/after
comparisons); emits JSON.

Usage:
    python battery_driver.py <extraction_path> <target> <descend 0|1>
        <avoid_json> <budget_seconds> <max_iterations> <tree_max_nodes>
        <tree_max_chars> <stats_top> <descend_share> <max_descent>

``target`` is a dotted qualname, a ``file:line:funcname`` key, or "" for the
harness's run(). ``avoid_json`` is a JSON list of ``file:line:funcname`` keys
the descent must stop before (functions earlier iterations worked on).

Descent: while one in-repo callee accounts for at least ``descend_share`` of
the current function's time (through that call edge), move to it, up to
``max_descent`` levels.
"""

from __future__ import annotations

import cProfile
import json
import pstats
import sys
import traceback

import _sw_common
import call_tree_driver


def _loc(key) -> str:
    return f"{key[0]}:{key[1]}:{key[2]}"


def _descend(stats, key, names, *, share, max_descent, avoid):
    chain = [names.short(key)]
    stopped_before = None
    for _ in range(max_descent):
        total = stats.stats[key][3]
        if total <= 0:
            break
        edges = [
            (child, e)
            for child, e in stats.all_callees.get(key, {}).items()
            if child[0] != "~" and _sw_common.in_repo(child[0])
        ]
        if not edges:
            break
        child, e = max(edges, key=lambda ce: ce[1][3])
        if child == key or e[3] < share * total:
            break
        if _loc(child) in avoid:
            stopped_before = names.label(child)
            break
        chain.append(f"{names.short(child)} ({e[3] / total:.0%} of its caller's time)")
        key = child
    return key, chain, stopped_before


def main() -> int:
    a = sys.argv
    extraction_path, target, descend = a[1], a[2], a[3] == "1"
    avoid = set(json.loads(a[4]))
    budget, max_iterations = float(a[5]), int(a[6])
    tree_max_nodes, tree_max_chars, stats_top = int(a[7]), int(a[8]), int(a[9])
    share, max_descent = float(a[10]), int(a[11])
    _sw_common.setup_path()
    try:
        mod = _sw_common.load_extraction(extraction_path)
        code = mod.run.__code__
        run_key = (code.co_filename, code.co_firstlineno, code.co_name)
        state = mod.setup()
        iterations = _sw_common.budget_iterations(
            mod.run, state, max_iterations=max_iterations, budget_seconds=budget
        )
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(iterations):
            mod.run(state)
        profiler.disable()
        stats = pstats.Stats(profiler)
        stats.calc_callees()
        start = _sw_common.pstats_key(target) if target else run_key
        if start not in stats.stats:
            raise LookupError(
                f"{_sw_common.pstats_label(start)} was not called during run()"
            )
        names = call_tree_driver._Names()
        focus, chain, stopped_before = (
            _descend(
                stats, start, names, share=share, max_descent=max_descent, avoid=avoid
            )
            if descend
            else (start, [names.short(start)], None)
        )
        tree = call_tree_driver.render(
            stats,
            focus,
            run_key,
            iterations=iterations,
            node_threshold=0.005,
            edge_threshold=0.001,
            max_nodes=tree_max_nodes,
            max_chars=tree_max_chars,
        )
        total = stats.stats[run_key][3]
        ranked = sorted(
            (
                k
                for k in stats.stats
                if k != run_key and "_lsprof" not in k[2] and "disable" != k[2]
            ),
            key=lambda k: stats.stats[k][3],
            reverse=True,
        )[:stats_top]
        table = [
            {
                "key": _loc(k),
                "short": names.short(k),
                "label": names.label(k),
                "calls_per_run": round(stats.stats[k][1] / iterations, 2),
                "self_ms": round(stats.stats[k][2] / iterations * 1e3, 4),
                "cum_ms": round(stats.stats[k][3] / iterations * 1e3, 4),
                "pct": round(100.0 * stats.stats[k][3] / total, 1) if total else 0.0,
            }
            for k in ranked
        ]
        qualname = None
        try:
            if focus[0] != "~":
                qualname = _sw_common.full_qualname(_sw_common.find_function_at(*focus))
        except LookupError:
            pass
        payload = {
            "iterations": iterations,
            "run_ms": round(total / iterations * 1e3, 4),
            "focus": {
                "file": focus[0],
                "line": focus[1],
                "name": focus[2],
                "qualname": qualname,
                "short": names.short(focus),
                "cum_ms": round(stats.stats[focus][3] / iterations * 1e3, 4),
            },
            "focus_is_run": focus == run_key,
            "chain": chain,
            "stopped_before": stopped_before,
            "tree": tree["text"],
            "stats": table,
        }
    except Exception:
        payload = {"error": traceback.format_exc(limit=3)}
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
