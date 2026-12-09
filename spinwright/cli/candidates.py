from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field

from spinwright import config as cfg_mod
from spinwright.cli import extract as cli_extract  # workspace resolver only
from spinwright.extraction import discovery, eligibility, selection
from spinwright.extraction.extract import sanitize_test_id
from spinwright.repo import venv as venv_mod

Scanned = list[tuple[discovery.NodeDuration, eligibility.EligibilityResult]]


@dataclass
class Selection:
    """The ordered picks (first = the one to optimize) plus what was cut."""

    strategy: str
    picks: list[selection.Candidate]
    seed: int | None = None
    group_by: str = ""
    groups: list[selection.Group] = field(default_factory=list)
    low_share: list[selection.Candidate] = field(default_factory=list)
    min_share: float = 0.0
    skipped_extracted: list[str] = field(default_factory=list)
    profiled: bool = False


def _load_config(path: str | None) -> cfg_mod.Config:
    if path:
        return cfg_mod.load(path)
    return cfg_mod.default()


def _scan(
    ws,
    cfg: cfg_mod.Config,
    *,
    test_paths: tuple[str, ...] = (),
) -> tuple[Scanned, discovery.DiscoveryReport]:
    scope = ", ".join(test_paths) if test_paths else "full suite"
    print(f"discovering slow tests ({scope}, with --durations=0) ...", file=sys.stderr)
    report = discovery.discover_verbose(
        venv_python=venv_mod.python_executable(ws),
        repo_dir=ws.repo_dir,
        slow_threshold_seconds=cfg.test_selection.slow_threshold_seconds,
        pytest_paths=test_paths,
    )
    print(f"  pytest exit code: {report.returncode}", file=sys.stderr)
    print(
        f"  found {len(report.durations)} test(s) at or above "
        f"{cfg.test_selection.slow_threshold_seconds}s",
        file=sys.stderr,
    )
    results: Scanned = []
    for nd in report.durations:
        test_file = ws.repo_dir / nd.nodeid.split("::")[0]
        if not test_file.exists():
            continue
        r = eligibility.check(
            test_file,
            nd.nodeid,
            allow_pure_conftest_imports=cfg.eligibility.allow_pure_conftest_imports,
        )
        results.append((nd, r))
    return results, report


def _select(
    ws,
    cfg: cfg_mod.Config,
    scanned: Scanned,
    *,
    strategy: str,
    group_by: str,
    seed: int | None,
    profile: bool,
) -> Selection:
    ts = cfg.test_selection
    eligible = [nd for nd, r in scanned if r.eligible]
    if strategy == "slowest":
        picks = [selection.Candidate(nd.nodeid, nd.seconds) for nd in eligible]
        return Selection(strategy=strategy, picks=picks)

    corpus = ws.repo_dir / cfg.corpus.dir
    skipped: list[str] = []
    cands: list[selection.Candidate] = []
    for nd in eligible:
        if (
            ts.skip_extracted
            and (corpus / f"{sanitize_test_id(nd.nodeid)}.py").exists()
        ):
            skipped.append(nd.nodeid)
            continue
        cands.append(selection.Candidate(nd.nodeid, nd.seconds))
    if skipped:
        print(
            f"  skipping {len(skipped)} test(s) already extracted to {cfg.corpus.dir}/",
            file=sys.stderr,
        )
    groups = selection.rank_groups(cands, by=group_by, top_k=ts.top_k_groups)
    short = selection.shortlist(groups, ts.profile_max_tests)
    kept, low = short, []
    profiled = False
    if profile and short:
        print(
            f"profiling {len(short)} test(s) from the top {len(groups)} group(s) "
            "for time spent in the package ...",
            file=sys.stderr,
        )
        try:
            times = discovery.profile_package_time(
                venv_mod.python_executable(ws),
                ws.repo_dir,
                [c.nodeid for c in short],
                corpus_dir=corpus,
            )
        except discovery.ProfileError as e:
            print(f"  warning: {e}\n  → ordering without profile data", file=sys.stderr)
        else:
            profiled = True
            kept, low = selection.apply_package_time(
                short, times, min_share=ts.min_package_share
            )
            if not kept:
                print(
                    f"  warning: no test spends {ts.min_package_share:.0%} of its "
                    "time in the package; ignoring that filter",
                    file=sys.stderr,
                )
                kept, low = selection.apply_package_time(short, times, min_share=0.0)
                if not kept:
                    kept = short
    if seed is None:
        seed = random.SystemRandom().randrange(2**31)
    print(f"  selection seed: {seed} (reproduce with --seed {seed})", file=sys.stderr)
    return Selection(
        strategy=strategy,
        picks=selection.order(kept, random.Random(seed)),
        seed=seed,
        group_by=group_by,
        groups=groups,
        low_share=low,
        min_share=ts.min_package_share,
        skipped_extracted=skipped,
        profiled=profiled,
    )


def _share(c: selection.Candidate) -> str:
    return f"{c.package_share:5.0%}" if c.package_share is not None else "    -"


def _print_human(scanned: Scanned, sel: Selection, *, limit: int = 50) -> None:
    rejected = [(nd, r) for nd, r in scanned if not r.eligible]
    print()
    if sel.strategy == "grouped":
        print(f"Strategy: grouped by {sel.group_by} (seed {sel.seed})")
        print()
        print(f"Top groups by total slow-test time ({len(sel.groups)}):")
        for g in sel.groups:
            print(f"  {g.total_seconds:8.3f}s  {len(g.tests):4d} test(s)   {g.key}")
        print()
        heading = "Eligible candidates, in pick order (the first is the pick)"
        cols = "  duration  pkg%   nodeid"
    else:
        heading = "Eligible candidates, slowest first"
        cols = ""
    print(f"{heading} ({len(sel.picks)}):")
    if cols and sel.profiled:
        print(cols)
    for c in sel.picks[:limit]:
        share = f"  {_share(c)}" if sel.profiled else ""
        print(f"  {c.seconds:7.3f}s{share}   {c.nodeid}")
    if len(sel.picks) > limit:
        print(f"  ... ({len(sel.picks) - limit} more)")
    if sel.low_share:
        print()
        print(
            f"Dropped: under {sel.min_share:.0%} of time in the package "
            f"({len(sel.low_share)}):"
        )
        for c in sel.low_share[:limit]:
            print(f"  {c.seconds:7.3f}s  {_share(c)}   {c.nodeid}")
        if len(sel.low_share) > limit:
            print(f"  ... ({len(sel.low_share) - limit} more)")
    if sel.skipped_extracted:
        print()
        print(f"Skipped: already extracted ({len(sel.skipped_extracted)}):")
        for n in sel.skipped_extracted[:limit]:
            print(f"  {n}")
    print()
    print(f"Rejected candidates ({len(rejected)}):")
    for nd, r in rejected[:limit]:
        codes = ",".join(sorted({reason.code for reason in r.reasons}))
        print(f"  {nd.seconds:7.3f}s   {nd.nodeid}  [{codes}]")
    if len(rejected) > limit:
        print(f"  ... ({len(rejected) - limit} more)")


def _print_nodeids_only(sel: Selection) -> None:
    """One nodeid per line in pick order (grouped: the random order, first =
    the pick; slowest: duration desc). Pipe into ``head -1`` to choose."""
    for c in sel.picks:
        print(c.nodeid)


def _candidate_json(c: selection.Candidate) -> dict:
    return {
        "nodeid": c.nodeid,
        "duration_seconds": c.seconds,
        "group": c.group or None,
        "package_seconds": c.package_seconds,
        "package_share": c.package_share,
    }


def _print_json(
    scanned: Scanned, report: discovery.DiscoveryReport, sel: Selection
) -> None:
    payload = {
        "pytest_returncode": report.returncode,
        "strategy": sel.strategy,
        "seed": sel.seed,
        "group_by": sel.group_by or None,
        "groups": [
            {"group": g.key, "total_seconds": g.total_seconds, "tests": len(g.tests)}
            for g in sel.groups
        ],
        "picks": [_candidate_json(c) for c in sel.picks],
        "low_package_share": [_candidate_json(c) for c in sel.low_share],
        "skipped_extracted": sel.skipped_extracted,
        "candidates": [
            {
                "nodeid": nd.nodeid,
                "duration_seconds": nd.seconds,
                "eligible": r.eligible,
                "rejection_codes": sorted({reason.code for reason in r.reasons}),
            }
            for nd, r in scanned
        ],
    }
    print(json.dumps(payload, indent=2))


def run(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    ws = cli_extract._resolve_workspace(args.workspace)
    candidates, report = _scan(ws, cfg, test_paths=tuple(args.test_path))

    if not report.durations and report.returncode != 0:
        # Surface collection errors so the user knows what to fix.
        print("  pytest stdout tail:", file=sys.stderr)
        for line in report.stdout_tail.splitlines():
            print(f"    {line}", file=sys.stderr)
        if report.stderr_tail:
            print("  pytest stderr tail:", file=sys.stderr)
            for line in report.stderr_tail.splitlines():
                print(f"    {line}", file=sys.stderr)
        if report.returncode == 5:
            print(
                "  → pytest collected zero tests. Check --test-path or "
                "required test deps.",
                file=sys.stderr,
            )
        else:
            print(
                "  → collection likely errored above. Install missing test "
                "deps via `spinwright prep ... --requirements <file>` and "
                "rebuild the workspace.",
                file=sys.stderr,
            )

    ts = cfg.test_selection
    no_profile = getattr(args, "no_profile", False)
    sel = _select(
        ws,
        cfg,
        candidates,
        strategy=getattr(args, "strategy", None) or ts.strategy,
        group_by=getattr(args, "group_by", None) or ts.group_by,
        seed=getattr(args, "seed", None),
        profile=ts.profile and not no_profile,
    )
    if args.json:
        _print_json(candidates, report, sel)
    elif args.nodeids:
        _print_nodeids_only(sel)
    else:
        _print_human(candidates, sel, limit=args.limit)
    return 0
