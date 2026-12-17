"""Пайплайн 2: ограниченный ReAct-агент (design, глава 9).

LLM сама выбирает, какой инструмент вызвать следующим, но:
- набор инструментов фиксирован и только информационный;
- даты, бюджет, число людей и лимит дороги недоступны агенту как аргументы;
- число ходов и вызовов MCP ограничено;
- каждая поездка проверяется Python-кодом, рекомендовать можно только проверенные trip_id.
"""

import json
import time

from travel_decision.adapters.mcp.errors import AdapterError
from travel_decision.pipelines.base import BasePipeline, SearchOutcome
from travel_decision.service.llm import ToolCall
from travel_decision.service.models import TripStatus, UserIntent
from travel_decision.service.toolkit import (
    TRANSPORT_VALUES,
    BudgetExceeded,
    ToolInputError,
    TravelToolkit,
)

SYSTEM_PROMPT = """Ты агент, который подбирает поездку. Работаешь только через инструменты.

Условия пользователя ФИКСИРОВАНЫ, ты не можешь их менять и не передаёшь их инструментам:
{conditions}

Как работать:
1. suggest_destinations: получи города. Названия городов бери только оттуда.
2. Для города: search_transport, затем search_hotels, затем build_trips. \
build_trips проверяет бюджет, даты и время в дороге и выдаёт trip_id со статусом.
3. Если по городу нет билетов, отелей или поездки не проходят проверку, переходи к другому городу.
4. Закончи вызовом finish: перечисли trip_id (до {max_results}) только из результатов build_trips \
со статусом valid или partial. Если подходящих нет, вызови finish с пустым списком. \
Цены и даты не выдумывай и не пересказывай: их покажет система.

Лимиты: до {steps} ходов, до {calls} вызовов MCP, до {dests} городов. Перед каждым вызовом \
напиши одно короткое предложение, зачем он нужен. Не предлагай изменить бюджет или даты."""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool(
        "suggest_destinations",
        "Получить новые города-кандидаты под пожелания пользователя.",
        {
            "count": {
                "type": "integer",
                "description": "Сколько городов нужно (по умолчанию все свободные)",
            }
        },
        [],
    ),
    _tool(
        "search_transport",
        "Найти транспорт туда и обратно на даты пользователя. "
        "Тратит 2 вызова MCP на вид транспорта.",
        {
            "destination": {"type": "string", "description": "Город из suggest_destinations"},
            "transport_type": {
                "type": "string",
                "enum": TRANSPORT_VALUES,
                "description": "Вид транспорта; без него берётся вид по умолчанию",
            },
        },
        ["destination"],
    ),
    _tool(
        "search_hotels",
        "Найти отели в городе на даты пользователя. Тратит 1 вызов MCP.",
        {"destination": {"type": "string"}},
        ["destination"],
    ),
    _tool(
        "build_trips",
        "Собрать и проверить поездки по уже найденным билетам и отелям города.",
        {"destination": {"type": "string"}},
        ["destination"],
    ),
    _tool(
        "finish",
        "Завершить поиск и выбрать лучшие поездки.",
        {
            "trip_ids": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string", "description": "1-2 предложения: что нашли и почему"},
        },
        ["trip_ids"],
    ),
]


class ReactPipeline(BasePipeline):
    name = "react"
    title = "ReAct-агент"

    def _conditions(self, toolkit: TravelToolkit) -> str:
        c = toolkit.criteria
        lines = [
            f"- маршрут: из {c.origin}"
            + (f" в {toolkit.explicit_destination}" if toolkit.explicit_destination else ""),
            f"- даты: {c.departure_date.isoformat()} — {c.return_date.isoformat()}",
            f"- путешественников: {c.travelers}",
            f"- бюджет на всё: {c.budget_rub} ₽",
            "- дорога в одну сторону: "
            + (f"до {c.max_travel_minutes} мин" if c.max_travel_minutes else "без ограничения"),
            f"- пожелания: {', '.join(c.preferences) or 'нет'}",
            f"- виды транспорта: {', '.join(c.transport_types) or 'любые'}",
        ]
        return "\n".join(lines)

    async def _search(self, toolkit: TravelToolkit, intent: UserIntent) -> SearchOutcome:
        limits = self.limits
        system = SYSTEM_PROMPT.format(
            conditions=self._conditions(toolkit),
            max_results=limits.max_results,
            steps=limits.react_max_steps,
            calls=limits.max_mcp_calls,
            dests=limits.max_destinations,
        )
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": "Найди подходящие поездки."},
        ]
        outcome = SearchOutcome()
        self._finished: dict | None = None
        nudged = False

        for step in range(1, limits.react_max_steps + 1):
            self.trace.metrics.steps = step
            response = await self.llm.complete(messages, purpose=f"react_step_{step}", tools=TOOLS)
            messages.append(response.message)

            if not response.tool_calls:
                if nudged or step == limits.react_max_steps:
                    break
                nudged = True
                messages.append({"role": "user", "content": "Заверши работу вызовом finish."})
                continue

            for call in response.tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": await self._run_tool(toolkit, call),
                    }
                )
            if self._finished is not None:
                break

        if self._finished is None:
            outcome.notes.append(
                "Агент не завершил поиск вызовом finish (лимит ходов или нет вызова): "
                "показаны лучшие из найденных проверенных поездок."
            )
            self.trace.add("python", "react:forced_finish", {"steps": self.trace.metrics.steps})
        else:
            outcome.chosen_ids = self._finished["valid_ids"]
            outcome.agent_summary = self._finished["summary"]
            if self._finished["unknown_ids"]:
                outcome.notes.append(
                    f"Агент назвал непроверенные или неподходящие trip_id, они отброшены: "
                    f"{self._finished['unknown_ids']}"
                )
        return outcome

    async def _run_tool(self, toolkit: TravelToolkit, call: ToolCall) -> str:
        started = time.perf_counter()
        args: dict = {}
        try:
            args = json.loads(call.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("аргументы должны быть JSON-объектом")
            result = await self._dispatch(toolkit, call.name, args)
        except (ToolInputError, ValueError, KeyError, TypeError) as e:
            result = {
                "error": str(e) if not isinstance(e, KeyError) else f"не хватает аргумента {e}"
            }
        except BudgetExceeded as e:
            result = {"error": str(e), "hint": "Лимит исчерпан: вызови finish."}
        except AdapterError as e:
            result = {"error": f"Сбой источника данных: {e}"}
        self.trace.add(
            "tool",
            call.name,
            {"arguments": args, "result": result},
            int((time.perf_counter() - started) * 1000),
        )
        return json.dumps(result, ensure_ascii=False, default=str)

    async def _dispatch(self, toolkit: TravelToolkit, name: str, args: dict) -> dict:
        if name == "suggest_destinations":
            found = await toolkit.suggest_destinations(args.get("count"))
            return {
                "destinations": [{"name": c.name, "reason": c.reason} for c in found],
                "slots_left": toolkit.destinations_left,
            }
        if name == "search_transport":
            return await toolkit.search_transport(args["destination"], args.get("transport_type"))
        if name == "search_hotels":
            return await toolkit.search_hotels(args["destination"])
        if name == "build_trips":
            state = toolkit._state(args["destination"])
            if not (state.transport_searched and state.hotels_searched):
                raise ToolInputError(
                    "Сначала вызови search_transport и search_hotels для этого города."
                )
            trips = toolkit.build_trips(args["destination"])
            by_status = {s.value: sum(t.status is s for t in trips) for s in TripStatus}
            return {
                "destination": state.candidate.name,
                "trips_by_status": by_status,
                "violations": toolkit.violations(trips),
                "best": toolkit.trips_summary(trips),
            }
        if name == "finish":
            ids = [str(i) for i in args.get("trip_ids", [])]
            valid = [
                i
                for i in ids
                if i in toolkit.trips and toolkit.trips[i].status is not TripStatus.NOT_FEASIBLE
            ]
            self._finished = {
                "valid_ids": valid,
                "unknown_ids": [i for i in ids if i not in valid],
                "summary": args.get("summary") or None,
            }
            return {"accepted": valid, "rejected": self._finished["unknown_ids"]}
        raise ToolInputError(
            f"Неизвестный инструмент {name!r}. Есть: {[t['function']['name'] for t in TOOLS]}"
        )
