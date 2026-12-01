from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

from spinwright import config as cfg_mod
from spinwright.cli._extraction_arg import resolve_extraction
from spinwright.cli._models import build_roles
from spinwright.llm import factory as factory_mod
from spinwright.llm.providers.base import Provider
from spinwright.optimization import optimize as opt_mod
from spinwright.repo import workspace as workspace_mod


def _load_config(path: str | None) -> cfg_mod.Config:
    if path:
        return cfg_mod.load(path)
    return cfg_mod.default()


def _resolve_workspace(workspace_arg: str) -> workspace_mod.Workspace:
    root = Path(workspace_arg).expanduser().resolve()
    return workspace_mod.reuse(root)


# Extraction resolution moved to cli._extraction_arg (shared with measure/run).


def _report(result: opt_mod.OptimizationResult) -> None:
    bw = result.baseline_walltime
    cw = result.candidate_walltime
    bcg = result.baseline_callgrind
    ccg = result.candidate_callgrind
    print()
    if result.accepted:
        print(f"Optimization ACCEPTED for {Path(result.nodeid_or_extraction).name}")
    else:
        print(f"Optimization REJECTED for {Path(result.nodeid_or_extraction).name}")
        print(f"  reason: {result.rejection_reason}")

    print(f"  gate metric: {result.gate_metric}")
    if bw is not None:
        print(
            f"  baseline walltime:  best={bw.best_seconds * 1e6:.2f} us  median={bw.median_seconds * 1e6:.2f} us  stddev={bw.stddev_seconds * 1e6:.2f} us"
        )
    if cw is not None:
        print(
            f"  candidate walltime: best={cw.best_seconds * 1e6:.2f} us  median={cw.median_seconds * 1e6:.2f} us  stddev={cw.stddev_seconds * 1e6:.2f} us"
        )
    if result.relative_walltime_improvement is not None:
        print(f"  walltime delta:     {result.relative_walltime_improvement:+.2%}")
    if bcg is not None:
        print(
            f"  baseline callgrind:  {bcg.instructions:,} inst/call  (N={bcg.autoscale_iterations:,})"
        )
    if ccg is not None:
        print(
            f"  candidate callgrind: {ccg.instructions:,} inst/call  (N={ccg.autoscale_iterations:,})"
        )
    if result.relative_callgrind_improvement is not None:
        print(f"  callgrind delta:    {result.relative_callgrind_improvement:+.2%}")
    if result.relative_improvement is not None:
        print(
            f"  primary delta:      {result.relative_improvement:+.2%} (threshold {result.threshold:.0%})"
        )
    if (
        bw is not None
        and cw is not None
        and bw.peak_memory_bytes is not None
        and cw.peak_memory_bytes is not None
    ):
        print(
            f"  peak memory/call:   {bw.peak_memory_bytes:,} B → "
            f"{cw.peak_memory_bytes:,} B"
        )
    if result.commit_sha:
        print(f"  commit:    {result.commit_sha}")
    if result.reverted_paths:
        print(f"  reverted:  {len(result.reverted_paths)} file(s) restored to HEAD")
    if result.conversation:
        c = result.conversation
        print(
            f"  supervisor: turns={len(c.turns)} stop_reason={c.stop_reason} "
            f"tokens in={c.input_tokens} out={c.output_tokens}"
        )
    for i, w in enumerate(result.worker_conversations, start=1):
        print(
            f"  worker #{i}:  turns={len(w.turns)} stop_reason={w.stop_reason} "
            f"tokens in={w.input_tokens} out={w.output_tokens}"
        )
    if result.review is not None:
        r = result.review
        print(f"  supervisor review (advisory): {r.verdict}")
        for label, text in (
            ("performance", r.performance),
            ("complexity", r.complexity),
            ("memory", r.memory),
            ("summary", r.summary),
            ("error", r.error or ""),
        ):
            if text.strip():
                print(f"    {label}: {' '.join(text.split())}")
    if result.diff:
        label = "applied diff" if result.accepted else "attempted diff (reverted)"
        lines = result.diff.splitlines()
        cap = 80
        print(f"  {label}{' (first %d lines)' % cap if len(lines) > cap else ''}:")
        for line in lines[:cap]:
            print(f"    {line}")
        if len(lines) > cap:
            print(f"    ... ({len(lines) - cap} more lines)")
        if result.commit_sha:
            print()
            print(
                f"  see the full commit with:  git -C <ws>/repo show {result.commit_sha}"
            )


def _progress(msg: str) -> None:
    """Stream agent progress to stderr (flushed for CI logs)."""
    print(f"[spinwright] {msg}", file=sys.stderr, flush=True)


def run(
    args: argparse.Namespace,
    *,
    provider_factory: Callable[[str], tuple[Provider, str]] = factory_mod.make_provider,
) -> int:
    cfg = _load_config(args.config)
    ws = _resolve_workspace(args.workspace)
    extraction = resolve_extraction(ws.root, args.extraction, corpus_dir=cfg.corpus.dir)
    models = build_roles(
        args,
        cfg,
        lambda sup, wrk: factory_mod.make_roles(sup, wrk, factory=provider_factory),
    )
    if models is None:
        return 2

    result = opt_mod.optimize_once(
        ws=ws,
        extraction_path=extraction,
        config=cfg,
        models=models,
        on_progress=_progress,
    )
    _report(result)
    return 0 if result.accepted else 1
