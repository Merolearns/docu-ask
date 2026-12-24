"""Tests for the ask.py CLI argument handling.

--k 0 or negative used to sail through: retrieve() returns nothing
for k <= 0, so the CLI printed "couldn't find anything relevant"
and exited 0 for questions the documents do answer. The web API
already rejected k < 1 with a 400; the CLI now errors the same way.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import ask


def test_cli_rejects_nonpositive_k(monkeypatch, capsys):
    for bad in ("0", "-1"):
        monkeypatch.setattr(
            sys, "argv", ["ask.py", "factory reset?", "--k", bad])
        with pytest.raises(SystemExit) as exc:
            ask.main()
        assert exc.value.code != 0
    assert "couldn't find" not in capsys.readouterr().out


def test_cli_k_one_still_answers(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv",
        ["ask.py", "how do I factory reset the widget?",
         "--k", "1", "--no-llm"])
    assert ask.main() == 0
    out = capsys.readouterr().out
    assert "acme-widget-manual.md chunk" in out
