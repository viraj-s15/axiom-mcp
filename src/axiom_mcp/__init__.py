"""Axiom MCP - Model Context Protocol implementation."""

from importlib.metadata import version

__version__ = version("axiom-mcp")

from .server import AxiomMCP
from .cli import app as cli_app

__all__ = ["AxiomMCP", "cli_app"]
