"""Choosing which test to optimize (``spinwright candidates``, strategy
"grouped").

Slow tests are grouped by test class (or module); the groups with the most
total slow-test time mark the slow *areas* of the suite. A shortlist from the
top groups is optionally profiled to find how much of each test's time is
spent inside the target package (``discovery.profile_package_time``); tests
that are mostly test-side work are dropped. The survivors are put in a random
order: pick a group uniformly, then a test within it weighted by its package
time, and repeat. The first entry is the pick; the seed makes it reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from spinwright.extraction.drivers._sw_pkgtime import is_package_file

__all__ = [
    "Candidate",
    "Group",
    "group_key",
    "rank_groups",
    "shortlist",
    "apply_package_time",
    "order",
    "is_package_file",
]


@dataclass(frozen=True)
class Candidate:
    nodeid: str
    seconds: float
    group: str = ""
    package_seconds: float | None = None
    package_share: float | None = None

    @property
    def weight(self) -> float:
        w = self.package_seconds if self.package_seconds is not None else self.seconds
        return max(w, 1e-9)


@dataclass(frozen=True)
class Group:
    key: str
    total_seconds: float
    tests: tuple[Candidate, ...]  # slowest first


def group_key(nodeid: str, by: str) -> str:
    """``a/test_x.py::TestA::test_b`` → ``a/test_x.py::TestA`` (by="class") or
    ``a/test_x.py`` (by="module"). Module-level tests group by file either way."""
    path, *parts = nodeid.split("::")
    if by == "class" and len(parts) > 1:
        return "::".join([path, *parts[:-1]])
    return path


def rank_groups(cands: list[Candidate], *, by: str, top_k: int) -> list[Group]:
    """Group candidates and keep the ``top_k`` groups by total duration."""
    buckets: dict[str, list[Candidate]] = {}
    for c in cands:
        key = group_key(c.nodeid, by)
        buckets.setdefault(key, []).append(replace(c, group=key))
    groups = [
        Group(
            key=key,
            total_seconds=sum(c.seconds for c in members),
            tests=tuple(sorted(members, key=lambda c: c.seconds, reverse=True)),
        )
        for key, members in buckets.items()
    ]
    groups.sort(key=lambda g: (-g.total_seconds, g.key))
    return groups[: max(top_k, 1)]


def shortlist(groups: list[Group], limit: int) -> list[Candidate]:
    """Round-robin across groups, slowest first within each, up to ``limit``."""
    out: list[Candidate] = []
    depth = 0
    while len(out) < limit:
        added = False
        for g in groups:
            if depth < len(g.tests):
                out.append(g.tests[depth])
                added = True
                if len(out) >= limit:
                    break
        if not added:
            break
        depth += 1
    return out


def apply_package_time(
    cands: list[Candidate],
    times: dict,  # nodeid -> discovery.PackageTime
    *,
    min_share: float,
) -> tuple[list[Candidate], list[Candidate]]:
    """Attach profile results; split into (kept, dropped). Tests the profile
    pass didn't record are dropped (they errored before the call phase)."""
    kept: list[Candidate] = []
    dropped: list[Candidate] = []
    for c in cands:
        t = times.get(c.nodeid)
        if t is None:
            dropped.append(c)
            continue
        c = replace(c, package_seconds=t.package_seconds, package_share=t.share)
        (kept if t.share >= min_share else dropped).append(c)
    return kept, dropped


def order(cands: list[Candidate], rng: random.Random) -> list[Candidate]:
    """Random order: choose a group uniformly among those with tests left,
    then a test in it weighted by ``Candidate.weight``."""
    pools: dict[str, list[Candidate]] = {}
    for c in cands:
        pools.setdefault(c.group, []).append(c)
    out: list[Candidate] = []
    while pools:
        key = rng.choice(sorted(pools))
        pool = pools[key]
        pick = rng.choices(pool, weights=[c.weight for c in pool], k=1)[0]
        pool.remove(pick)
        if not pool:
            del pools[key]
        out.append(pick)
    return out
