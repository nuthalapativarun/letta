"""Unit tests for the PostgreSQL upsert tags fix (issue #3301).

Verifies that Tool.model_fields_set correctly distinguishes between
tags that were explicitly set (should update) vs default empty list (should preserve).
"""

import pytest

from letta.schemas.tool import Tool as PydanticTool


def test_tool_explicit_empty_tags_in_fields_set():
    """Tool created with tags=[] explicitly should have 'tags' in model_fields_set."""
    tool = PydanticTool(
        name="test_tool",
        source_code="def test_tool(): return 'hello'",
        json_schema={"name": "test_tool", "parameters": {"type": "object", "properties": {}}},
        tags=[],
    )
    assert "tags" in tool.model_fields_set


def test_tool_default_tags_not_in_fields_set():
    """Tool created without tags should NOT have 'tags' in model_fields_set."""
    tool = PydanticTool(
        name="test_tool",
        source_code="def test_tool(): return 'hello'",
        json_schema={"name": "test_tool", "parameters": {"type": "object", "properties": {}}},
    )
    assert "tags" not in tool.model_fields_set


def test_tool_nonempty_tags_in_fields_set():
    """Tool created with explicit tags should have 'tags' in model_fields_set."""
    tool = PydanticTool(
        name="test_tool",
        source_code="def test_tool(): return 'hello'",
        json_schema={"name": "test_tool", "parameters": {"type": "object", "properties": {}}},
        tags=["alpha", "beta"],
    )
    assert "tags" in tool.model_fields_set
    assert tool.tags == ["alpha", "beta"]
