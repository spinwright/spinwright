# Extraction notes for `static_frame/test/unit/test_reduce.py::test_reduce_to_frame_a1`

- Source nodeid: `static_frame/test/unit/test_reduce.py::test_reduce_to_frame_a1`
- Source path (repo-relative): `static_frame/test/unit/test_reduce.py`
- Source kind: function
- Source commit SHA: `cf92497d7714c3e0d4092f5e5ca60be3569c334e`
- Extraction date (UTC): 2026-12-01T22:34:42+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() goes through the same path as the test: iter_group_array_items(0), then ReduceDispatchAligned.from_label_map, then to_frame. Scaling to 100k rows keeps the same 10 groups and the same code path. The original assertions compared against hardcoded values for 100 rows, so they can't be reused at this size. verify() replaces them with an independent per-group numpy reference that checks the column labels, the group key order and every reduced value, which keeps their substance. setup() is deterministic and does no I/O, and run() only writes its own result slot.
