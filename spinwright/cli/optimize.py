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
from spinwright.measurement.runner import DriverError
from spinwright.optimization import loop as loop_mod
from spinwright.optimization import reference as reference_mod
from spinwright.optimization import optimize as opt_mod
from spinwright.profiling import cprofile
from spinwright.repo import venv as venv_mod
from spinwright.repo import workspace as workspace_mod


def _load_config(path: str | None) -> cfg_mod.Config:
    if path:
        return cfg_mod.load(path)
    return cfg_mod.default()


def _resolve_workspace(workspace_arg: str) -> workspace_mod.Workspace:
    root = Path(workspace_arg).expanduser().resolve()
    return workspace_mod.reuse(root)


# Extraction resolution moved to cli._extraction_arg (shared with measure/run).


def _rounds(conv) -> int:
    """Model responses (assistant turns) in a conversation."""
    return sum(1 for t in conv.turns if t.role == "assistant")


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

    if result.focus is not None:
        print(f"  focus: {result.focus.qualname or result.focus.funcname}")
        if len(result.focus_chain) > 1:
            print(f"    path: {' → '.join(result.focus_chain)}")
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
    if result.total_improvement is not None:
        print(
            f"  primary delta:      {result.relative_improvement:+.2%} this patch; "
            f"{result.total_improvement:+.2%} vs {result.reference_label} "
            f"(threshold {result.threshold:.0%})"
        )
    elif result.relative_improvement is not None:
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
    if result.lint_output:
        print("  lint findings remain (after the worker's lint-fix rounds):")
        for line in result.lint_output.splitlines()[:20]:
            print(f"    {line}")
    if result.commit_sha:
        print(f"  commit:    {result.commit_sha}")
    if result.reverted_paths:
        print(f"  reverted:  {len(result.reverted_paths)} file(s) restored to HEAD")
    if result.conversation:
        c = result.conversation
        print(
            f"  supervisor: rounds={_rounds(c)} stop_reason={c.stop_reason} "
            f"tokens in={c.input_tokens} out={c.output_tokens}"
        )
    for i, w in enumerate(result.worker_conversations, start=1):
        print(
            f"  worker #{i}:  rounds={_rounds(w)} stop_reason={w.stop_reason} "
            f"tokens in={w.input_tokens} out={w.output_tokens}"
        )
    for i, m in enumerate(result.candidate_measures, start=1):
        if "error" in m:
            print(f"  candidate snapshot #{i}: error")
        else:
            print(
                f"  candidate snapshot #{i}: {m['improvement']} "
                f"{m.get('metric', 'median walltime')} "
                f"(verify {'passed' if m['verify_passed'] else 'FAILED'})"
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


def _pick_focus(
    ws: workspace_mod.Workspace, extraction: Path, cfg: cfg_mod.Config
) -> opt_mod.FocusHint | None:
    """Pick the hottest in-repo function the same way ``run``'s loop does
    (one cProfile pass + ``loop.select_focus``). Returns None if profiling
    fails or nothing qualifies; the attempt then runs without a focus."""
    _progress("profiling to pick a focus…")
    try:
        prof = cprofile.profile_cprofile(
            venv_mod.python_executable(ws),
            extraction,
            iterations=200,
            cwd=ws.repo_dir,
        )
    except DriverError as e:
        _progress(f"focus profiling failed, continuing without a focus: {e}")
        return None
    focus = loop_mod.select_focus(
        prof, ws.repo_dir.resolve(), [], corpus_dir=cfg.corpus.dir
    )
    if focus is not None:
        _progress(f"focus → {focus.qualname or focus.funcname}")
    return focus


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

    focus = (
        None if getattr(args, "no_focus", False) else _pick_focus(ws, extraction, cfg)
    )
    result = opt_mod.optimize_once(
        ws=ws,
        extraction_path=extraction,
        config=cfg,
        models=models,
        focus_hint=focus,
        on_progress=_progress,
        reference=reference_mod.measure_unchanged(
            ws, extraction, cfg, on_progress=_progress
        ),
    )
    _report(result)
    return 0 if result.accepted else 1
