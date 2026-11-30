"""Committed report artifacts must not carry an absolute home path.

The reports are published provenance: a path like ``C:\\Users\\<name>\\...``
identifies the maintainer's machine and makes the artifact non-portable. The
generators write repo-relative paths; this test keeps a future edit from
reintroducing an absolute one.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPORTS = Path(__file__).resolve().parent.parent / "reports"
ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]|Users[\\/]|/home/")


def _strings(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


def test_committed_reports_do_not_leak_absolute_paths():
    reports = sorted(REPORTS.glob("*.json"))
    assert reports, "no committed report artifacts found"
    offenders = []
    for report in reports:
        payload = json.loads(report.read_text(encoding="utf-8"))
        for where, value in _strings(payload):
            if ABSOLUTE.search(value):
                offenders.append(f"{report.name}{where} = {value}")
    assert not offenders, "absolute paths in committed reports:\n" + "\n".join(
        offenders)


def test_report_scan_rejects_a_known_bad_value():
    """Guard the guard: the pattern must catch a Windows home path."""
    assert ABSOLUTE.search(r"C:\Users\someone\research\report.json")
    assert ABSOLUTE.search("/home/someone/report.json")
    assert not ABSOLUTE.search("reports/report.json")
