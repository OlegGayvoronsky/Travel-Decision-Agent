"""Трассировка запуска: список событий для UI и метрики (design, глава 12)."""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from travel_decision.service.models import RunMetrics, TraceEvent

MAX_STR = 4000


def jsonable(obj: Any) -> Any:
    """Привести данные к JSON-виду (Decimal, даты, модели) и обрезать длинные строки."""

    def default(o: Any) -> Any:
        if isinstance(o, BaseModel):
            return o.model_dump(mode="json")
        if isinstance(o, Decimal):
            return str(o)
        if isinstance(o, date | datetime):
            return o.isoformat()
        if isinstance(o, set | frozenset | tuple):
            return list(o)
        return str(o)

    def cut(v: Any) -> Any:
        if isinstance(v, str):
            return v if len(v) <= MAX_STR else v[:MAX_STR] + f"… (+{len(v) - MAX_STR} симв.)"
        if isinstance(v, list):
            return [cut(x) for x in v]
        if isinstance(v, dict):
            return {k: cut(x) for k, x in v.items()}
        return v

    return cut(json.loads(json.dumps(obj, default=default, ensure_ascii=False)))


class Trace:
    def __init__(self, on_event: Callable[[TraceEvent], None] | None = None):
        self._t0 = time.perf_counter()
        self.events: list[TraceEvent] = []
        self.metrics = RunMetrics()
        self.on_event = on_event

    def add(
        self, kind: str, name: str, data: dict | None = None, duration_ms: int | None = None
    ) -> TraceEvent:
        event = TraceEvent(
            t_ms=int((time.perf_counter() - self._t0) * 1000),
            kind=kind,
            name=name,
            data=jsonable(data or {}),
            duration_ms=duration_ms,
        )
        self.events.append(event)
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # UI не должен ломать работу пайплайна
                pass
        return event

    @contextmanager
    def span(self, kind: str, name: str, data: dict | None = None) -> Iterator[dict]:
        """Событие с длительностью. Внутри блока в `out` можно дописать результат."""
        out: dict = {}
        started = time.perf_counter()
        try:
            yield out
        except Exception as e:
            self.add(
                "error",
                name,
                {**(data or {}), "error": repr(e)},
                int((time.perf_counter() - started) * 1000),
            )
            raise
        else:
            self.add(
                kind, name, {**(data or {}), **out}, int((time.perf_counter() - started) * 1000)
            )

    def mcp_hook(self, event: dict) -> None:
        """Подписка на McpClient.on_call."""
        self.metrics.mcp_calls += 1
        if not event["ok"]:
            self.metrics.mcp_errors += 1
        data = {
            "arguments": event["arguments"],
            **({"response": event["response"]} if event["ok"] else {"error": event["error"]}),
        }
        self.add("mcp" if event["ok"] else "error", event["tool"], data, event["duration_ms"])

    def finish(self) -> RunMetrics:
        self.metrics.elapsed_s = round(time.perf_counter() - self._t0, 2)
        return self.metrics
