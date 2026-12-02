"""Release-coupling checks: the reusable workflow and example stub must
reference the same version as the package, so a caller pinned to a
workflow tag installs the matching spinwright from PyPI."""

from __future__ import annotations

import re
from pathlib import Path

import spinwright

ROOT = Path(__file__).resolve().parent.parent


def test_workflow_default_install_spec_matches_version():
    text = (ROOT / ".github" / "workflows" / "optimize.yml").read_text()
    m = re.search(
        r"spinwright_install_spec:.*?default:\s*\"([^\"]+)\"", text, re.DOTALL
    )
    assert m is not None
    assert m.group(1) == f"spinwright=={spinwright.__version__}"


def test_example_stub_pins_matching_tag():
    text = (ROOT / "examples" / "github-action.yml").read_text()
    # Match the active `uses:` line, not the commented examples.
    m = re.search(r"^\s+uses:\s*\S+/optimize\.yml@(\S+)", text, re.MULTILINE)
    assert m is not None
    assert m.group(1) == f"v{spinwright.__version__}"
