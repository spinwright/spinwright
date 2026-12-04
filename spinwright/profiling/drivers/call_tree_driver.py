"""Run inside the target venv. Profiles run(state) under cProfile and renders
the call graph below a root as a pruned, indented text tree (the information
gprof2dot draws, as lean text); emits JSON.

Usage:
    python call_tree_driver.py <extraction_path> <target> <iterations>
        <node_threshold> <edge_threshold> <max_nodes> <max_chars> [<budget_seconds>]

``target`` is a dotted qualname, a ``file:line:funcname`` key, or "" for the
harness's run(). Thresholds are fractions of run()'s total time.

Each function is expanded once and given an ``[id]``; later edges to it print
``→ [id] name``, which also stops recursion. All percentages are of run()'s
total time, so they are comparable across roots.
"""

from __future__ import annotations

import cProfile
import gc
import heapq
import inspect
import json
import pstats
import sys
import traceback

import _sw_common

_SELF_TOP = 8


def _fmt_calls(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


class _Names:
    """Maps pstats keys to ``Class.method`` qualnames, scanning live function
    objects once (``find_function_at`` per node would rescan gc each time)."""

    def __init__(self) -> None:
        self._map: dict | None = None

    def short(self, key) -> str:
        if key[0] == "~":
            return key[2]
        if self._map is None:
            self._map = {}
            for obj in gc.get_objects():
                if inspect.isfunction(obj):
                    c = obj.__code__
                    self._map.setdefault(
                        (c.co_filename, c.co_firstlineno, c.co_name),
                        obj.__qualname__,
                    )
        return self._map.get(key, key[2])

    def label(self, key) -> str:
        name = self.short(key)
        if key[0] == "~":
            return f"{name} (C)"
        return f"{name} ({_sw_common.short_path(key[0])}:{key[1]})"


def render(
    stats: pstats.Stats,
    root,
    run_key,
    *,
    iterations: int,
    node_threshold: float,
    edge_threshold: float,
    max_nodes: int,
    max_chars: int,
) -> dict:
    stats.calc_callees()
    total = stats.stats[run_key][3]
    if total <= 0:
        raise RuntimeError("run() recorded no time")
    names = _Names()

    def pct(x: float) -> float:
        return 100.0 * x / total

    ids: dict = {}
    rows: list[tuple[str, bool]] = []  # (line, introduces a new node)

    def edges(key):
        out = [
            (child, e)
            for child, e in stats.all_callees.get(key, {}).items()
            if e[3] >= edge_threshold * total
            and stats.stats[child][3] >= node_threshold * total
        ]
        out.sort(key=lambda ce: ce[1][3], reverse=True)
        return out

    # Candidates, like gprof2dot: everything reachable from the root through
    # edges above the thresholds (counted for the "omitted" note).
    reachable = {root}
    frontier = [root]
    while frontier:
        key = frontier.pop()
        for child, _ in edges(key):
            if child not in reachable:
                reachable.add(child)
                frontier.append(child)
    # Grow the shown set from the root, always adding the connected function
    # with the most total time (so every shown function has a shown caller).
    # Each function is then expanded once, under its "home" caller: the
    # earlier-placed caller whose edge carries the most time (so a shared
    # helper appears under its main path, not wherever the walk first meets
    # it; "earlier-placed" keeps the home links acyclic).
    order = {root: 0}
    heap: list = []
    tick = 0

    def push_children(key) -> None:
        nonlocal tick
        for child, _ in edges(key):
            if child not in order:
                tick += 1
                heapq.heappush(heap, (-stats.stats[child][3], tick, child))

    push_children(root)
    while heap and len(order) < max(max_nodes, 1):
        _, _, key = heapq.heappop(heap)
        if key in order:
            continue
        order[key] = len(order)
        push_children(key)

    def best_parent(key, *, earlier_only: bool):
        rank = order[key]
        best = None
        for parent, e in stats.stats[key][4].items():
            if parent not in order or e[3] < edge_threshold * total:
                continue
            if earlier_only and order[parent] >= rank:
                continue
            if best is None or e[3] > best[1]:
                best = (parent, e[3])
        return best[0] if best else None

    # Home = the shown caller with the largest edge, wherever it was placed
    # (a big shared function is often placed before its main caller, since
    # placement follows total time). If that makes a home chain loop instead
    # of reaching the root, fall back to the best earlier-placed caller,
    # which always exists (the one that put it on the heap) and can't loop.
    home: dict = {
        key: best_parent(key, earlier_only=False) for key in order if key != root
    }

    def reaches_root(key) -> bool:
        seen = set()
        while key != root:
            if key in seen:
                return False
            seen.add(key)
            key = home[key]
        return True

    changed = True
    while changed:
        changed = False
        for key in order:
            if key != root and not reaches_root(key):
                home[key] = best_parent(key, earlier_only=True)
                changed = True
    omitted = len(reachable) - len(order)

    # Pre-assign ids in print order so forward references ("expanded below")
    # can name them too.
    def assign(key) -> None:
        ids[key] = len(ids) + 1
        for child, _ in edges(key):
            if home.get(child) == key and child not in ids:
                assign(child)

    assign(root)
    expanded: set = set()

    def visit(key, edge_ct: float, edge_calls: int, depth: int, parent) -> None:
        lead = f"{pct(edge_ct):5.1f}% ×{_fmt_calls(edge_calls):<5} " + "  " * depth
        if key not in ids:
            return
        if key in expanded or (parent is not None and home.get(key) != parent):
            # Back-references to small edges are noise (e.g. isinstance
            # from 20 places); the node's own line gives its total.
            if edge_ct >= node_threshold * total:
                where = "" if key in expanded else " (below)"
                rows.append((f"{lead}→ [{ids[key]}] {names.short(key)}{where}", False))
            return
        expanded.add(key)
        cc, nc, tt, ct, callers = stats.stats[key]
        line = f"{lead}[{ids[key]}] {names.label(key)}  self {pct(tt):.1f}%"
        if len(callers) > 1 and pct(ct) - pct(edge_ct) >= 0.05:
            line += f"  (total {pct(ct):.1f}%, {len(callers)} callers)"
        rows.append((line, True))
        for child, e in edges(key):
            visit(child, e[3], e[1], depth + 1, key)

    _, root_nc, _, root_ct, _ = stats.stats[root]
    visit(root, root_ct, root_nc, 0, None)

    if root == run_key:
        header = (
            f"Call graph of run() over {iterations} calls, cProfile total "
            f"{total * 1e3:.1f} ms."
        )
    else:
        header = (
            f"Call graph from {names.label(root)} ({pct(root_ct):.1f}% of "
            f"run()'s time) over {iterations} run() calls, cProfile total "
            f"{total * 1e3:.1f} ms. Node totals and edges below the root are "
            "whole-run figures (they can include calls via other callers)."
        )
    legend = (
        "Each line: % of run()'s time through that call edge, calls on it, "
        "[id] function, self %. Omitted: functions under "
        f"{node_threshold * 100:g}% and edges under {edge_threshold * 100:g}%; "
        '"→ [id]" = expanded elsewhere (under its largest caller).'
    )
    shown = [k for k in ids]
    shown.sort(key=lambda k: stats.stats[k][2], reverse=True)
    self_line = "Most self time: " + ", ".join(
        f"{names.short(k)} {pct(stats.stats[k][2]):.1f}%" for k in shown[:_SELF_TOP]
    )

    budget = max_chars - len(header) - len(legend) - len(self_line) - 60
    body: list[str] = []
    used = 0
    for i, (line, new) in enumerate(rows):
        if used + len(line) + 1 > budget:
            omitted += sum(1 for _, n in rows[i:] if n)
            break
        body.append(line)
        used += len(line) + 1
    if omitted:
        body.append(f"... ({omitted} more functions omitted)")
    text = "\n".join([header, legend, "", *body, "", self_line])
    return {
        "text": text,
        "root": _sw_common.pstats_label(root),
        "total_seconds": round(total, 6),
        "nodes": len(ids),
        "omitted": omitted,
    }


def main() -> int:
    extraction_path, target = sys.argv[1], sys.argv[2]
    iterations = int(sys.argv[3])
    node_threshold, edge_threshold = float(sys.argv[4]), float(sys.argv[5])
    max_nodes, max_chars = int(sys.argv[6]), int(sys.argv[7])
    budget = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    _sw_common.setup_path()
    try:
        mod = _sw_common.load_extraction(extraction_path)
        code = mod.run.__code__
        run_key = (code.co_filename, code.co_firstlineno, code.co_name)
        root = _sw_common.pstats_key(target) if target else run_key
        state = mod.setup()
        iterations = _sw_common.budget_iterations(
            mod.run, state, max_iterations=iterations, budget_seconds=budget
        )
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(iterations):
            mod.run(state)
        profiler.disable()
        stats = pstats.Stats(profiler)
        if root not in stats.stats:
            raise LookupError(
                f"{_sw_common.pstats_label(root)} was not called during run()"
            )
        payload = render(
            stats,
            root,
            run_key,
            iterations=iterations,
            node_threshold=node_threshold,
            edge_threshold=edge_threshold,
            max_nodes=max_nodes,
            max_chars=max_chars,
        )
    except Exception:
        payload = {"error": traceback.format_exc(limit=3)}
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
