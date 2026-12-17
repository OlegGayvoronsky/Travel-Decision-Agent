"""Универсальный MCP-клиент (mcp 2.x): подключение, проверка аргументов, вызов, JSON на выходе.

Клиент ничего не знает про конкретный сервер (Tutu или другой): формат ответов разбирают провайдеры.

Два режима:
- `async with client:` держит одно соединение на весь запуск (быстрее, используют пайплайны);
- без `async with` каждый вызов открывает своё соединение (удобно для скриптов).
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from jsonschema import ValidationError, validate
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from .errors import (
    AdapterError,
    McpArgumentsError,
    McpConnectionError,
    McpResponseError,
    McpToolError,
    McpToolNotFound,
)

log = logging.getLogger(__name__)

# Фабрика соединения: возвращает async context manager, который отдаёт mcp.Client.
Connector = Callable[[], Any]


def _unwrap(exc: BaseException) -> BaseException:
    """anyio заворачивает исключения в ExceptionGroup, достаём наши ошибки обратно."""
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            inner = _unwrap(sub)
            if isinstance(inner, AdapterError):
                return inner
    return exc


def _summarize(payload: Any) -> dict:
    """Короткая сводка ответа для трассировки: длины списков верхнего уровня."""
    if isinstance(payload, dict):
        return {k: len(v) if isinstance(v, list) else type(v).__name__ for k, v in payload.items()}
    return {"type": type(payload).__name__}


class McpClient:
    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
        retries: int = 2,
        connector: Connector | None = None,
        on_call: Callable[[dict], None] | None = None,
    ):
        self.url = url
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self.on_call = on_call  # хук для трассировки: получает dict с описанием вызова
        self._connector = connector or self._http_connector
        self._schemas: dict[str, dict] = {}
        self._stack: AsyncExitStack | None = None
        self._session: Client | None = None

    # ---------- соединение ----------

    @asynccontextmanager
    async def _http_connector(self) -> AsyncIterator[Client]:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        async with create_mcp_http_client(headers=headers) as http_client:
            transport = streamable_http_client(self.url, http_client=http_client)
            async with Client(transport, read_timeout_seconds=self.timeout) as session:
                yield session

    async def __aenter__(self) -> "McpClient":
        stack = AsyncExitStack()
        try:
            self._session = await stack.enter_async_context(self._connector())
        except BaseException as e:
            await stack.aclose()
            raise McpConnectionError(f"{self.url}: {_unwrap(e)}") from e
        self._stack = stack
        return self

    async def __aexit__(self, *exc_info) -> None:
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    @asynccontextmanager
    async def _use_session(self) -> AsyncIterator[Client]:
        if self._session is not None:
            yield self._session
        else:
            async with self._connector() as session:
                yield session

    # ---------- инструменты ----------

    async def _load_schemas(self, session: Client) -> None:
        if self._schemas:
            return
        cursor = None
        for _ in range(20):
            page = await session.list_tools(cursor=cursor)
            for tool in page.tools:
                self._schemas[tool.name] = tool.input_schema or {}
            cursor = page.next_cursor
            if not cursor:
                return
        raise McpResponseError("Слишком много страниц в списке инструментов")

    async def list_tools(self) -> dict[str, dict]:
        """Имя инструмента -> inputSchema. Нужно для исследования сервера."""
        try:
            async with asyncio.timeout(self.timeout):
                async with self._use_session() as session:
                    await self._load_schemas(session)
        except Exception as e:
            raise McpConnectionError(f"{self.url}: {_unwrap(e)}") from e
        return dict(self._schemas)

    def _prepare(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Проверить аргументы по схеме. Целые числа сверх maximum схемы (page_size) обрезаем."""
        if name not in self._schemas:
            raise McpToolNotFound(
                f"Инструмент {name!r} не найден. Доступны: {sorted(self._schemas)}"
            )
        schema = self._schemas[name]
        props = schema.get("properties", {})
        args = dict(arguments)
        for key, value in args.items():
            maximum = props.get(key, {}).get("maximum")
            if isinstance(value, int) and not isinstance(value, bool) and maximum is not None:
                args[key] = min(value, maximum)
        try:
            validate(instance=args, schema=schema)
        except ValidationError as e:
            raise McpArgumentsError(f"{name}: {e.message}") from e
        return args

    async def _call_once(self, name: str, arguments: dict[str, Any]) -> Any:
        async with self._use_session() as session:
            await self._load_schemas(session)
            args = self._prepare(name, arguments)
            result = await session.call_tool(name, args)
        return self._to_json(name, result)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        last_exc: BaseException | None = None
        started = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                async with asyncio.timeout(self.timeout):
                    payload = await self._call_once(name, arguments)
                self._notify(name, arguments, started, ok=True, payload=payload)
                return payload
            except Exception as e:
                err = _unwrap(e)
                if isinstance(err, AdapterError):  # повтор не поможет
                    self._notify(name, arguments, started, ok=False, error=err)
                    raise err from None
                last_exc = err
                log.warning("MCP %s: попытка %d не удалась: %r", name, attempt + 1, err)
                if attempt < self.retries:
                    await asyncio.sleep(2**attempt * 0.5)
        error = McpConnectionError(f"{self.url} / {name}: {last_exc!r}")
        self._notify(name, arguments, started, ok=False, error=error)
        raise error from last_exc

    @staticmethod
    def _to_json(name: str, result) -> Any:
        text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
        if result.is_error:
            raise McpToolError(f"{name}: {text[:500]}")
        if result.structured_content:
            return result.structured_content
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise McpResponseError(f"{name}: ответ не JSON: {text[:300]!r}") from e

    def _notify(self, name, arguments, started, *, ok, payload=None, error=None) -> None:
        if self.on_call is None:
            return
        event = {
            "tool": name,
            "arguments": arguments,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "ok": ok,
        }
        if ok:
            event["response"] = _summarize(payload)
        else:
            event["error"] = str(error)
        try:
            self.on_call(event)
        except Exception:  # трассировка не должна ломать поиск
            log.exception("on_call hook failed")
