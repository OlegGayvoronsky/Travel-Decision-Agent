import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from jsonschema import ValidationError, validate
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from .errors import (
    McpArgumentsError,
    McpConnectionError,
    McpResponseError,
    McpToolError,
    McpToolNotFound,
)

log = logging.getLogger(__name__)


class McpClient:
    """Универсальный клиент: подключение, проверка аргументов по схеме, вызов, возвращает JSON."""

    def __init__(self, url: str, timeout: float = 30.0, retries: int = 2):
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self._schemas: dict[str, dict] = {}

    @asynccontextmanager
    async def _session(self):
        async with streamablehttp_client(self.url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def _load_schemas(self, session: ClientSession) -> None:
        if not self._schemas:
            tools = await session.list_tools()
            self._schemas = {t.name: t.inputSchema for t in tools.tools}

    async def list_tools(self) -> dict[str, dict]:
        try:
            async with asyncio.timeout(self.timeout):
                async with self._session() as session:
                    await self._load_schemas(session)
        except Exception as e:
            raise McpConnectionError(f"{self.url}: {e}") from e
        return dict(self._schemas)

    def _validate(self, name: str, arguments: dict[str, Any]) -> None:
            if name not in self._schemas:
                raise McpToolNotFound(
                    f"Инструмент {name!r} не найден. "
                    f"Доступны следующие инструменты: {sorted(self._schemas)}"
                )
            try:
                validate(instance=arguments, schema=self._schemas[name])
            except ValidationError as e:
                raise McpArgumentsError(f"{name}: {e.message}") from e

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        last_exc: Exception | None = None

        for attempt in range(self.retries + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    async with self._session() as session:
                        await self._load_schemas(session)

                        self._validate(name, arguments)
                        result = await session.call_tool(name, arguments)
                return self._to_json(name, result)
            except (McpToolNotFound, McpArgumentsError, McpToolError, McpResponseError):
                raise
            except Exception as e:
                last_exc = e
                log.warning("MCP %s. Попытка %d не удалась: %s", name, attempt + 1, e)
                await asyncio.sleep(2**attempt * 0.5)
        raise McpConnectionError(f"{self.url} / {name}: {last_exc}") from last_exc

    @staticmethod
    def _to_json(name: str, result) -> Any:
        text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")

        if result.isError:
            raise McpToolError(f"{name}: {text[:500]}")
        
        if getattr(result, "structuredContent", None):
            return result.structuredContent
        
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise McpResponseError(f"{name}: ответ не JSON: {text[:300]!r}") from e