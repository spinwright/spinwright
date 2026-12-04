from __future__ import annotations

import frame_fixtures as ff
import numpy as np

import static_frame as sf  # noqa: F401  (target package)

DSL_LARGE = "s(100000,3)|v(int,str,bool)"
DSL_SMALL = "s(10,3)|v(int,str,bool)"


def _build(dsl: str) -> sf.Frame:
    return ff.parse(dsl).assign[0].apply(lambda s: s % 4)


def setup() -> dict:
    # frame_fixtures parsing is deterministic; no RNG is used here.
    f_large = _build(DSL_LARGE)
    return {"f": f_large, "post1": None, "post2": None}


def run(state: dict) -> None:
    f = state["f"]
    post1 = tuple(f.iter_group(0, axis=0, drop=True))
    post2 = tuple(f.iter_group_items(0, axis=0, drop=True))
    state["post1"] = post1
    state["post2"] = post2


def verify(state: dict) -> None:
    # 1. Exact original assertions on the small fixture from the test.
    f = _build(DSL_SMALL)
    post1 = tuple(f.iter_group(0, axis=0, drop=True))
    assert len(post1) == 2
    assert post1[0].to_pairs() == (
        (1, ((3, "zuVU"), (5, "zJXD"), (6, "zPAQ"), (7, "zyps"))),
        (2, ((3, True), (5, False), (6, True), (7, True))),
    ), post1[0].to_pairs()
    assert post1[1].to_pairs() == (
        (
            1,
            (
                (0, "zaji"),
                (1, "zJnC"),
                (2, "zDdR"),
                (4, "zKka"),
                (8, "zyG5"),
                (9, "zvMu"),
            ),
        ),
        (
            2,
            (
                (0, True),
                (1, False),
                (2, False),
                (4, False),
                (8, True),
                (9, False),
            ),
        ),
    ), post1[1].to_pairs()

    post2 = tuple(f.iter_group_items(0, axis=0, drop=True))
    assert len(post2) == 2
    assert post2[0][0] == 0
    assert post2[0][1].shape == (4, 2)
    assert post2[1][0] == 3
    assert post2[1][1].shape == (6, 2)

    # 2. Invariants on the large measured result.
    f_large = state["f"]
    n_rows = f_large.shape[0]
    p1 = state["post1"]
    p2 = state["post2"]

    assert len(p1) == 4, len(p1)
    assert len(p2) == 4, len(p2)
    assert sum(g.shape[0] for g in p1) == n_rows
    assert sum(v.shape[0] for _, v in p2) == n_rows
    assert all(g.shape == (g.shape[0], 2) for g in p1)
    assert all(v.shape[1] == 2 for _, v in p2)

    keys = [k for k, _ in p2]
    assert keys == [0, 1, 2, 3], keys
    col0 = f_large.iloc[:, 0]
    for (k, v), g in zip(p2, p1):
        assert v.shape == g.shape
        # every row in the group must have column-0 value equal to the key
        assert np.all(np.asarray(col0.loc[g.index].values) == k)
