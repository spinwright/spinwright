import numpy as np

import frame_fixtures as ff
from static_frame.core.reduce import ReduceDispatchAligned
from static_frame.core.util import IterNodeType

LABEL_MAP = {1: np.sum, 2: np.min, 3: np.max, 4: np.sum}
ROWS = 100_000


def setup() -> dict:
    # ff.parse is deterministic for a given spec string.
    f = ff.parse(f"s({ROWS},5)|v(int64, int64, int64, int64, int64)")
    f = f.assign[0].apply(lambda s: s % 10)
    return {"frame": f, "result": None}


def run(state: dict) -> None:
    f = state["frame"]
    f_iter = f.iter_group_array_items(0)
    ra = ReduceDispatchAligned(
        f_iter, f.columns, yield_type=IterNodeType.VALUES
    ).from_label_map(LABEL_MAP)
    state["result"] = ra.to_frame()


def verify(state: dict) -> None:
    f = state["frame"]
    f2 = state["result"]
    data = f.values
    keys = data[:, 0]
    # Reference: for each mapped column c and func, reduce column c within
    # each group of column 0 (group keys 0..9).
    expected = []
    for c, func in LABEL_MAP.items():
        inner = []
        for g in range(10):
            vals = data[keys == g, c]
            inner.append((g, func(vals)))
        expected.append((c, tuple(inner)))
    expected = tuple(expected)
    actual = f2.to_pairs()
    assert len(actual) == len(expected)
    for (ac, ainner), (ec, einner) in zip(actual, expected):
        assert ac == ec, (ac, ec)
        assert len(ainner) == len(einner)
        for (ag, av), (eg, ev) in zip(ainner, einner):
            assert ag == eg, (ag, eg)
            assert int(av) == int(ev), (ac, ag, av, ev)
