"""Minimal ``.env`` loader (no third-party dependency).

At CLI startup, ``load_dotenv`` reads ``./.env`` (the current working
directory) and sets any variable that isn't already in the environment.
Real environment variables always win, so CI secrets and explicit
``export``s are never overridden.

Supported syntax, a common subset of python-dotenv / docker-compose:

    # comment
    KEY=value
    export KEY=value            # optional ``export`` prefix
    KEY = value                 # whitespace around ``=`` is ignored
    KEY=value # trailing comment (unquoted values only; needs a space before #)
    KEY='literal $value # kept'  # single quotes: taken verbatim
    KEY="line1\\nline2"          # double quotes: \\n \\t \\" \\\\ escapes
    KEY=                         # empty value

Not supported: variable interpolation (``${OTHER}``) and multi-line values.
Lines that don't parse are skipped and reported by line number (never by
content, since they may hold secrets).
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


@dataclass
class DotenvResult:
    path: Path
    loaded: list[str] = field(default_factory=list)  # keys newly set
    skipped: list[str] = field(default_factory=list)  # keys already in env
    bad_lines: list[int] = field(default_factory=list)  # 1-based line numbers


def parse_dotenv(text: str) -> tuple[dict[str, str], list[int]]:
    """Parse ``.env`` text into ``({key: value}, bad_line_numbers)``.
    Later assignments of the same key win."""
    values: dict[str, str] = {}
    bad: list[int] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            bad.append(lineno)
            continue
        value = _parse_value(rest.strip())
        if value is None:
            bad.append(lineno)
            continue
        values[key] = value
    return values, bad


def _parse_value(rest: str) -> str | None:
    """Return the value for the text after ``=``, or None if malformed."""
    if not rest:
        return ""
    quote = rest[0]
    if quote == "'":
        end = rest.find("'", 1)
        if end == -1 or not _only_comment_after(rest[end + 1 :]):
            return None
        return rest[1:end]
    if quote == '"':
        out: list[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if ch == "\\" and i + 1 < len(rest):
                nxt = rest[i + 1]
                out.append(_DOUBLE_QUOTE_ESCAPES.get(nxt, "\\" + nxt))
                i += 2
                continue
            if ch == '"':
                if not _only_comment_after(rest[i + 1 :]):
                    return None
                return "".join(out)
            out.append(ch)
            i += 1
        return None  # unterminated
    # Unquoted: a " #" starts a trailing comment.
    m = re.search(r"\s#", rest)
    if m:
        rest = rest[: m.start()]
    return rest.strip()


def _only_comment_after(tail: str) -> bool:
    tail = tail.strip()
    return not tail or tail.startswith("#")


def load_dotenv(
    path: str | Path | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> DotenvResult | None:
    """Load ``path`` (default ``./.env``) into ``environ`` (default
    ``os.environ``) without overriding existing keys. Returns None when the
    file doesn't exist."""
    env = os.environ if environ is None else environ
    p = Path(path) if path is not None else Path.cwd() / ".env"
    if not p.is_file():
        return None
    values, bad = parse_dotenv(p.read_text(encoding="utf-8"))
    result = DotenvResult(path=p, bad_lines=bad)
    for key, value in values.items():
        if key in env:
            result.skipped.append(key)
        else:
            env[key] = value
            result.loaded.append(key)
    return result
