"""Tests for the AxiomMCP server."""

from axiom_mcp import AxiomMCP


async def test_each_decorated_tool_runs_its_own_function() -> None:
    server = AxiomMCP("decorated-tools")

    @server.tool()
    def add(a: int, b: int) -> int:
        return a + b

    @server.tool()
    async def multiply(a: int, b: int) -> int:
        return a * b

    tools = await server.list_tools()
    added = await server.call_tool("add", {"a": 3, "b": 4})
    multiplied = await server.call_tool("multiply", {"a": 3, "b": 4})

    assert [tool.name for tool in tools] == ["add", "multiply"]
    assert added[0].text == "7"
    assert multiplied[0].text == "12"
