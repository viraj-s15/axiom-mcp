"""Basic tests for the axiom-mcp package."""

import tomllib
from pathlib import Path

from axiom_mcp import __version__


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text())["project"]

    assert __version__ == project["version"]
