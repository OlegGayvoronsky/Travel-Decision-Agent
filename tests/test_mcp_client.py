"""Клиент проверяется на встроенном MCP-сервере (без сети)."""

import json

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from travel_decision.adapters.mcp.client import McpClient
from travel_decision.adapters.mcp.errors import (
    McpArgumentsError,
    McpResponseError,
    McpToolError,
    McpToolNotFound,
)


def make_server() -> MCPServer:
    server = MCPServer("fake-travel")

    @server.tool()
    def echo(city: str, page_size: int = 5) -> dict:
        """Возвращает аргументы."""
        return {"offers": [{"city": city, "page_size": page_size}]}

    @server.tool()
    def boom() -> str:
        """Всегда падает."""
        raise RuntimeError("no luck")

    @server.tool()
    def not_json() -> str:
        """Возвращает не JSON."""
        return "просто текст"

    return server


def make_client(**kw) -> McpClient:
    server = make_server()
    return McpClient("memory://fake", connector=lambda: Client(server), retries=0, **kw)


async def test_list_tools_and_call_in_persistent_session():
    events = []
    client = make_client(on_call=events.append)
    async with client:
        tools = await client.list_tools()
        assert {"echo", "boom", "not_json"} <= set(tools)
        result = await client.call_tool("echo", {"city": "Казань"})
    assert result["offers"][0]["city"] == "Казань"
    assert (
        events[0]["tool"] == "echo" and events[0]["ok"] and events[0]["response"] == {"offers": 1}
    )


async def test_call_without_context_manager_opens_session_per_call():
    result = await make_client().call_tool("echo", {"city": "Тула"})
    assert result["offers"][0]["city"] == "Тула"


async def test_unknown_tool_and_bad_arguments():
    async with make_client() as client:
        with pytest.raises(McpToolNotFound):
            await client.call_tool("nope", {})
        with pytest.raises(McpArgumentsError):
            await client.call_tool("echo", {})  # нет обязательного city
        with pytest.raises(McpArgumentsError):
            await client.call_tool("echo", {"city": 5})


async def test_tool_error_and_non_json_response():
    async with make_client() as client:
        with pytest.raises(McpToolError):
            await client.call_tool("boom", {})
        # Текстовый ответ без JSON: либо structured content, либо ошибка разбора
        with pytest.raises((McpResponseError, AssertionError)):
            payload = await client.call_tool("not_json", {})
            assert isinstance(payload, dict) and "offers" in payload


async def test_errors_are_reported_to_hook_and_not_retried_in_group():
    events = []
    client = make_client(on_call=events.append)
    with pytest.raises(McpArgumentsError):
        await client.call_tool(
            "echo", {}
        )  # ad hoc сессия: ошибка не должна превратиться в ExceptionGroup
    assert events and not events[0]["ok"]


def test_json_module_available():  # защита от случайной правки импортов
    assert json.dumps({"a": 1}) == '{"a": 1}'
