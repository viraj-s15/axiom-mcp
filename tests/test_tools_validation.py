"""Tests for the tool validation helpers."""

import logging
from typing import Any

import pytest

from axiom_mcp.exceptions import ToolError
from axiom_mcp.tools import validate_schema, with_validation
from axiom_mcp.tools.base import Tool, ToolContext, ToolMetadata, ToolValidation

COUNT_SCHEMA = {
    "type": "object",
    "properties": {"count": {"type": "integer"}},
    "required": ["count"],
}
NAMES_SCHEMA = {"type": "array", "items": {"type": "string"}}


def make_tool(*, strict: bool = True) -> Tool:
    class CountTool(Tool):
        metadata = ToolMetadata(
            name="count",
            validation=ToolValidation(
                input_schema=COUNT_SCHEMA, output_schema=NAMES_SCHEMA, strict=strict
            ),
        )

    return CountTool()


@pytest.mark.parametrize(
    ("schema", "data"),
    [(COUNT_SCHEMA, {"count": 1}), (NAMES_SCHEMA, ["a"]), (NAMES_SCHEMA, [])],
)
def test_validate_schema_accepts_valid_data(schema: dict, data: Any) -> None:
    validate_schema(schema, data)


@pytest.mark.parametrize(
    ("schema", "data"),
    [(COUNT_SCHEMA, {}), (COUNT_SCHEMA, {"count": "1"}), (NAMES_SCHEMA, [1])],
)
def test_validate_schema_rejects_invalid_data(schema: dict, data: Any) -> None:
    with pytest.raises(ToolError, match="Schema validation failed"):
        validate_schema(schema, data)


def test_tool_accepts_valid_input_and_output() -> None:
    tool = make_tool()

    tool.validate_input({"count": 1})
    tool.validate_output(["a", "b"])


def test_strict_tool_rejects_invalid_input_and_output() -> None:
    tool = make_tool()

    with pytest.raises(ToolError, match="Invalid input for tool count"):
        tool.validate_input({"count": "1"})
    with pytest.raises(ToolError, match="Invalid output from tool count"):
        tool.validate_output([1])


def test_lenient_tool_only_warns(caplog: pytest.LogCaptureFixture) -> None:
    tool = make_tool(strict=False)

    with caplog.at_level(logging.WARNING):
        tool.validate_input({})
        tool.validate_output([1])

    assert "Input validation warning" in caplog.text
    assert "Output validation warning" in caplog.text


class RepeatTool(Tool):
    metadata = ToolMetadata(name="repeat")

    @with_validation(input_schema=COUNT_SCHEMA, output_schema=NAMES_SCHEMA)
    async def repeat(self, *, count: Any) -> list[Any]:
        return ["a"] * count if count < 3 else [count]


async def test_with_validation_checks_input_and_output() -> None:
    tool = RepeatTool()

    assert await tool.repeat(count=2) == ["a", "a"]
    with pytest.raises(ToolError, match="Schema validation failed"):
        await tool.repeat(count="2")
    with pytest.raises(ToolError, match="Schema validation failed"):
        await tool.repeat(count=3)


async def test_with_validation_can_be_turned_off() -> None:
    tool = RepeatTool(context=ToolContext(validation_enabled=False))

    assert await tool.repeat(count=3) == [3]
