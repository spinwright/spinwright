from __future__ import annotations

import os
from pathlib import Path

from spinwright import cli
from spinwright.envfile import load_dotenv, parse_dotenv


def test_parse_basic_forms():
    text = (
        "# comment\n"
        "\n"
        "A=1\n"
        "export B=two\n"
        "C = spaced \n"
        "D=val # trailing comment\n"
        "E=url#fragment\n"
        "F=\n"
    )
    values, bad = parse_dotenv(text)
    assert values == {
        "A": "1",
        "B": "two",
        "C": "spaced",
        "D": "val",
        "E": "url#fragment",
        "F": "",
    }
    assert bad == []


def test_parse_quoted_values():
    text = (
        "S='lit $x # kept'\n"
        'D="a\\nb \\"q\\" \\\\"\n'
        'C="v" # comment\n'
        "K=sk-ant-abc=def\n"
    )
    values, bad = parse_dotenv(text)
    assert values["S"] == "lit $x # kept"
    assert values["D"] == 'a\nb "q" \\'
    assert values["C"] == "v"
    assert values["K"] == "sk-ant-abc=def"  # only the first '=' splits
    assert bad == []


def test_parse_reports_bad_lines_by_number():
    text = 'OK=1\nnot a pair\n1BAD=x\nU="unterminated\nQ="x" junk\n'
    values, bad = parse_dotenv(text)
    assert values == {"OK": "1"}
    assert bad == [2, 3, 4, 5]


def test_parse_later_assignment_wins():
    values, _ = parse_dotenv("A=1\nA=2\n")
    assert values == {"A": "2"}


def test_load_does_not_override_existing(tmp_path: Path):
    f = tmp_path / ".env"
    f.write_text("NEW=from-file\nEXISTING=from-file\nEMPTY=from-file\n")
    env = {"EXISTING": "from-env", "EMPTY": ""}
    result = load_dotenv(f, environ=env)
    assert env == {"NEW": "from-file", "EXISTING": "from-env", "EMPTY": ""}
    assert result is not None
    assert result.loaded == ["NEW"]
    assert sorted(result.skipped) == ["EMPTY", "EXISTING"]


def test_load_missing_file_returns_none(tmp_path: Path):
    assert load_dotenv(tmp_path / ".env", environ={}) is None


def test_load_defaults_to_cwd(tmp_path: Path, monkeypatch):
    (tmp_path / ".env").write_text("X=1\n")
    monkeypatch.chdir(tmp_path)
    env: dict[str, str] = {}
    load_dotenv(environ=env)
    assert env == {"X": "1"}


def test_cli_loads_env_file_and_reports_names_only(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("SPINWRIGHT_TEST_KEY=s3cret\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SPINWRIGHT_TEST_KEY", raising=False)
    cli._load_env_file()
    assert os.environ["SPINWRIGHT_TEST_KEY"] == "s3cret"
    monkeypatch.delenv("SPINWRIGHT_TEST_KEY")
    err = capsys.readouterr().err
    assert "SPINWRIGHT_TEST_KEY" in err
    assert "s3cret" not in err
