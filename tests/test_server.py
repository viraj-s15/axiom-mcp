"""Tests for the AxiomMCP server."""

import pytest

from axiom_mcp import AxiomMCP
from axiom_mcp.exceptions import ToolError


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


async def test_decorated_tool_describes_its_arguments() -> None:
    server = AxiomMCP("tool-schema")

    @server.tool()
    def search(query: str, tags: list[str], limit: int = 10) -> str:
        return query

    [tool] = await server.list_tools()
    properties = tool.inputSchema["properties"]

    assert tool.inputSchema["type"] == "object"
    assert tool.inputSchema["required"] == ["query", "tags"]
    assert properties["query"]["type"] == "string"
    assert properties["tags"]["items"] == {"type": "string"}
    assert properties["limit"]["type"] == "integer"
    assert properties["limit"]["default"] == 10


@pytest.mark.parametrize(
    "arguments",
    [{}, {"count": "three"}, {"count": 3, "unknown": True}],
    ids=["missing", "wrong type", "unknown"],
)
async def test_decorated_tool_rejects_invalid_arguments(
    arguments: dict, request: pytest.FixtureRequest
) -> None:
    server = AxiomMCP(request.node.name)
    calls = []

    @server.tool()
    def record(count: int) -> None:
        calls.append(count)

    await server.list_tools()

    with pytest.raises(ToolError, match="Invalid tool input"):
        await server.call_tool("record", arguments)
    assert calls == []


async def test_decorated_tool_accepts_variable_keyword_arguments() -> None:
    server = AxiomMCP("tool-kwargs")

    @server.tool()
    def join(**parts: str) -> str:
        return "-".join(parts.values())

    await server.list_tools()
    result = await server.call_tool("join", {"first": "a", "second": "b"})

    assert result[0].text == "a-b"


@pytest.mark.parametrize(
    ("settings", "expected_calls"),
    [({}, 2), ({"cache_tool_results": True}, 1)],
    ids=["off by default", "enabled"],
)
async def test_repeated_calls_are_cached_only_when_enabled(
    settings: dict, expected_calls: int, request: pytest.FixtureRequest
) -> None:
    server = AxiomMCP(request.node.name, **settings)
    calls = []

    @server.tool()
    def send(message: str) -> str:
        calls.append(message)
        return "sent"

    await server.list_tools()
    await server.call_tool("send", {"message": "hi"})
    await server.call_tool("send", {"message": "hi"})

    assert len(calls) == expected_calls


async def test_logs_stay_out_of_stdio_messages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = AxiomMCP("stdio-logs")

    @server.tool()
    def ping() -> str:
        return "pong"

    await server.list_tools()
    await server.call_tool("ping", {})

    captured = capsys.readouterr()
    assert captured.out == ""
    assert '"tool": "ping"' in captured.err
