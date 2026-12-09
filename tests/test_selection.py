"""Grouped test selection: grouping, shortlist, package-time filter, random
order (``spinwright/extraction/selection.py``)."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from spinwright import config as cfg_mod
from spinwright.extraction import selection
from spinwright.extraction.discovery import PackageTime
from spinwright.extraction.drivers._sw_pkgtime import package_seconds

C = selection.Candidate


def test_group_key_class_and_module():
    assert selection.group_key("a/test_x.py::TestA::test_b", "class") == (
        "a/test_x.py::TestA"
    )
    assert selection.group_key("a/test_x.py::TestA::test_b", "module") == "a/test_x.py"
    assert selection.group_key("a/test_x.py::test_b", "class") == "a/test_x.py"


def test_rank_groups_by_total_time_and_top_k():
    cands = [
        C("t.py::A::a1", 1.0),  # one slow outlier
        C("t.py::B::b1", 0.4),
        C("t.py::B::b2", 0.4),
        C("t.py::B::b3", 0.4),  # B is slower in total
        C("t.py::C::c1", 0.1),
    ]
    groups = selection.rank_groups(cands, by="class", top_k=2)
    assert [g.key for g in groups] == ["t.py::B", "t.py::A"]
    assert groups[0].total_seconds == pytest.approx(1.2)
    assert all(c.group == "t.py::B" for c in groups[0].tests)


def test_shortlist_round_robins_slowest_first():
    groups = selection.rank_groups(
        [
            C("t.py::A::a1", 3),
            C("t.py::A::a2", 2),
            C("t.py::A::a3", 1),
            C("t.py::B::b1", 1),
        ],
        by="class",
        top_k=5,
    )
    short = selection.shortlist(groups, 3)
    assert [c.nodeid for c in short] == ["t.py::A::a1", "t.py::B::b1", "t.py::A::a2"]
    assert len(selection.shortlist(groups, 99)) == 4


def test_is_package_file(tmp_path: Path):
    repo = str(tmp_path)
    f = selection.is_package_file
    assert f(str(tmp_path / "pkg" / "core.py"), repo)
    assert not f(str(tmp_path / "pkg" / "test" / "unit" / "helpers.py"), repo)
    assert not f(str(tmp_path / "tests" / "util.py"), repo)
    assert not f(str(tmp_path / "pkg" / "test_core.py"), repo)
    assert not f(str(tmp_path / "pkg" / "core_test.py"), repo)
    assert not f(str(tmp_path / "conftest.py"), repo)
    assert not f(str(tmp_path / ".venv" / "lib" / "site-packages" / "np.py"), repo)
    assert not f(
        str(tmp_path / "spinwright" / "sw_h.py"), repo, str(tmp_path / "spinwright")
    )
    assert not f("/elsewhere/pkg/core.py", repo)
    assert not f("~", repo)


def test_package_seconds_counts_calls_into_the_package():
    pkg = lambda fn: fn.startswith("/r/pkg/")  # noqa: E731
    test_fn = ("/r/tests/test_a.py", 1, "test_a")
    entry = ("/r/pkg/core.py", 1, "entry")
    inner = ("/r/pkg/core.py", 9, "inner")
    builtin = ("~", 0, "<sum>")
    stats = {
        test_fn: (1, 1, 0.5, 2.0, {}),
        # entry called from the test: 1.2s inclusive counts.
        entry: (1, 1, 0.2, 1.2, {test_fn: (1, 1, 0.2, 1.2)}),
        # inner called from inside the package: already inside entry's time.
        inner: (1, 1, 1.0, 1.0, {entry: (1, 1, 1.0, 1.0)}),
        # builtin called by the test itself: not package time.
        builtin: (1, 1, 0.3, 0.3, {test_fn: (1, 1, 0.3, 0.3)}),
    }
    assert package_seconds(stats, pkg) == 1.2


def test_apply_package_time_filters_low_share():
    cands = [C("a", 1.0, "g"), C("b", 1.0, "g"), C("c", 1.0, "g")]
    times = {"a": PackageTime(1.0, 0.9), "b": PackageTime(1.0, 0.1)}
    kept, dropped = selection.apply_package_time(cands, times, min_share=0.3)
    assert [c.nodeid for c in kept] == ["a"]
    assert kept[0].package_share == 0.9
    assert [c.nodeid for c in dropped] == ["b", "c"]  # c was never recorded


def _spread() -> list[C]:
    # One group with a single very slow test, three groups of modest tests.
    return [
        C("t.py::Slow::s", 10.0, "t.py::Slow"),
        *(
            C(f"t.py::G{i}::t{j}", 0.1, f"t.py::G{i}")
            for i in range(3)
            for j in range(2)
        ),
    ]


def test_order_is_seeded_and_complete():
    cands = _spread()
    a = selection.order(cands, random.Random(7))
    b = selection.order(cands, random.Random(7))
    assert a == b
    assert sorted(c.nodeid for c in a) == sorted(c.nodeid for c in cands)


def test_first_pick_spreads_across_groups_not_by_duration():
    firsts = Counter(
        selection.order(_spread(), random.Random(seed))[0].group for seed in range(400)
    )
    # Groups are chosen uniformly, so the slow outlier's group wins ~1/4.
    assert set(firsts) == {"t.py::Slow", "t.py::G0", "t.py::G1", "t.py::G2"}
    assert firsts["t.py::Slow"] < 160


def test_within_group_weighting_prefers_package_time():
    cands = [
        C("g::hot", 0.1, "g", package_seconds=0.9),
        C("g::cold", 0.1, "g", package_seconds=0.01),
    ]
    firsts = Counter(
        selection.order(cands, random.Random(seed))[0].nodeid for seed in range(300)
    )
    assert firsts["g::hot"] > 250


def test_selection_config_keys_and_validation():
    cfg = cfg_mod.from_dict(
        {
            "test_selection": {
                "strategy": "slowest",
                "group_by": "module",
                "top_k_groups": 3,
                "profile": False,
                "min_package_share": 0.5,
                "top_k_candidates": 5,  # deprecated, still accepted
            }
        }
    )
    assert cfg.test_selection.strategy == "slowest"
    assert cfg.test_selection.group_by == "module"
    for bad in ({"strategy": "fastest"}, {"group_by": "package"}):
        with pytest.raises(ValueError):
            cfg_mod.from_dict({"test_selection": bad})
