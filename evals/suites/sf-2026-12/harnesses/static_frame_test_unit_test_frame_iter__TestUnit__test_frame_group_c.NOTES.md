# Extraction notes for `static_frame/test/unit/test_frame_iter.py::TestUnit::test_frame_group_c`

- Source nodeid: `static_frame/test/unit/test_frame_iter.py::TestUnit::test_frame_group_c`
- Source path (repo-relative): `static_frame/test/unit/test_frame_iter.py`
- Source kind: method
- Source commit SHA: `21dcab1da3ba288dd9ab4efdf29653548110a6fd`
- Extraction date (UTC): 2026-12-01T22:32:16+00:00
- Spinwright version: 1.1.0
- Written by (worker): `anthropic/claude-haiku-5-5`
- Reviewed by (supervisor): `anthropic/claude-opus-5-5`

## Supervisor review

- Verdict: **approve**
- Revision rounds: 0

run() calls the same Frame.iter_group and iter_group_items paths (axis=0, drop=True) on a larger frame. The groups are built fully by tuple(), and the only state writes are result slots that later calls don't read. verify() keeps every original assertion on the small fixture and adds sensible checks on the large result: four groups, row counts that add up, two columns per group, and each group's key matching its rows.
