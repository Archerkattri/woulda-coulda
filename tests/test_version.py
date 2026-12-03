"""Release metadata: the package version and licence match pyproject."""

import tomllib
from pathlib import Path

import woulda_coulda

ROOT = Path(__file__).resolve().parents[1]


def _project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_version_matches_pyproject():
    assert woulda_coulda.__version__ == _project()["version"]


def test_licence_metadata_and_file():
    assert _project()["license"] == "MIT"
    assert (ROOT / "LICENSE").is_file()
