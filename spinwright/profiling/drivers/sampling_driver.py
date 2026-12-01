"""Run inside the target venv. Samples run(state) with pyinstrument for a
fixed time budget and emits the call tree as text in JSON.

Usage:
    python sampling_driver.py <extraction_path> <seconds> <interval> <max_chars>
"""

from __future__ import annotations

import json
import sys
import time
import traceback

import _sw_common


def main() -> int:
    extraction_path = sys.argv[1]
    seconds, interval = float(sys.argv[2]), float(sys.argv[3])
    max_chars = int(sys.argv[4])
    _sw_common.setup_path()
    try:
        from pyinstrument import Profiler

        mod = _sw_common.load_extraction(extraction_path)
        state = mod.setup()
        mod.run(state)  # warm-up (imports, caches) outside the sample
        profiler = Profiler(interval=interval)
        calls = 0
        deadline = time.perf_counter() + seconds
        profiler.start()
        while time.perf_counter() < deadline:
            mod.run(state)
            calls += 1
        profiler.stop()
        text = profiler.output_text(unicode=False, color=False, show_all=False)
        truncated = len(text) > max_chars
        payload = {
            "seconds": seconds,
            "run_calls": calls,
            "tree": text[:max_chars],
            "truncated": truncated,
        }
    except Exception:
        payload = {"error": traceback.format_exc(limit=3)}
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
