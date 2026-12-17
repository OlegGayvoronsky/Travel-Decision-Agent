"""Подставные LLM и провайдер для тестов пайплайнов."""

import json
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

from travel_decision.adapters.mcp.base import Leg, TransportType, TravelProvider
from travel_decision.adapters.mcp.errors import McpToolError
from travel_decision.service.llm import LLMResponse, ToolCall
from travel_decision.service.models import HotelOffer, TransportOffer, TravelRequest

MSK = timezone(timedelta(hours=3))
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
TODAY = date(2026, 12, 16)  # среда


def transport(
    dest,
    day: date,
    hour: int,
    minutes: int,
    price: str,
    kind="avia",
    oid=None,
    origin="Москва",
    leg=Leg.FORTH,
) -> TransportOffer:
    dep = datetime(day.year, day.month, day.day, hour, 0, tzinfo=MSK)
    return TransportOffer(
        provider="fake",
        offer_id=oid or f"{kind}-{leg.value}-{dest}-{hour}-{price}",
        transport_type=kind,
        origin=origin,
        destination=dest,
        departure_at=dep,
        arrival_at=dep + timedelta(minutes=minutes),
        duration_minutes=minutes,
        travelers=2,
        total_price=Decimal(price),
        currency="RUB",
        retrieved_at=NOW,
        source_url="https://avia.tutu.ru/offers/?pin=x",
        link_kind="search_results",
    )


def hotel(dest, price: str, nights=2, oid=None) -> HotelOffer:
    return HotelOffer(
        provider="fake",
        offer_id=oid or f"hotel-{dest}-{price}",
        hotel_name=f"Отель {dest}",
        check_in=date(2026, 12, 18),
        check_out=date(2026, 12, 18) + timedelta(days=nights),
        guest_count=2,
        nights=nights,
        total_price=Decimal(price),
        currency="RUB",
        retrieved_at=NOW,
        source_url="https://hotel.tutu.ru/x",
    )


FRI, SUN = date(2026, 12, 18), date(2026, 12, 20)


def default_world() -> dict:
    """Казань и Нижний подходят, Тула не проходит по бюджету, Ярославль без билетов."""
    return {
        "Казань": dict(
            forth=[transport("Казань", FRI, 8, 90, "6000")],
            back=[transport("Москва", SUN, 18, 90, "6000", origin="Казань", leg=Leg.BACK)],
            hotels=[hotel("Казань", "8000")],
        ),
        "Нижний Новгород": dict(
            forth=[transport("Нижний Новгород", FRI, 9, 200, "3000", kind="rail")],
            back=[
                transport(
                    "Москва",
                    SUN,
                    17,
                    200,
                    "3500",
                    kind="rail",
                    origin="Нижний Новгород",
                    leg=Leg.BACK,
                )
            ],
            hotels=[hotel("Нижний Новгород", "5000")],
        ),
        "Тула": dict(
            forth=[transport("Тула", FRI, 8, 120, "1000")],
            back=[transport("Москва", SUN, 18, 120, "1000", origin="Тула", leg=Leg.BACK)],
            hotels=[hotel("Тула", "40000")],
        ),
        "Ярославль": dict(forth=[], back=[], hotels=[]),
    }


class FakeProvider(TravelProvider):
    name = "fake"

    def __init__(self, world=None, fail_hotels_for=()):
        self.world = world if world is not None else default_world()
        self.fail_hotels_for = set(fail_hotels_for)
        self.calls: list[tuple] = []
        self.entered = 0

    async def __aenter__(self):
        self.entered += 1
        return self

    async def search_transport(
        self, request: TravelRequest, leg: Leg, transport_type=TransportType.ANY
    ):
        self.calls.append(("transport", request.destination, leg, transport_type))
        data = self.world.get(request.destination, {})
        return list(data.get("forth" if leg is Leg.FORTH else "back", []))

    async def search_hotels(self, request: TravelRequest):
        self.calls.append(("hotels", request.destination))
        if request.destination in self.fail_hotels_for:
            raise McpToolError("search_hotels: boom")
        return list(self.world.get(request.destination, {}).get("hotels", []))


class FakeLLM:
    """Отвечает по purpose. Для ReAct принимает готовый сценарий ходов."""

    def __init__(
        self,
        intent=None,
        destinations=("Казань", "Нижний Новгород", "Тула", "Ярославль"),
        react_script=None,
        explain_fail=False,
    ):
        self.intent = (
            intent
            if intent is not None
            else {
                "origin": "Москва",
                "travelers": 2,
                "duration_days": 3,
                "budget_rub": 30000,
                "max_travel_minutes": 240,
                "preferences": ["история", "река"],
                "relative_dates": "nearest_weekend",
            }
        )
        self.destinations = list(destinations)
        self.react_script = list(react_script or [])
        self.explain_fail = explain_fail
        self.calls: list[tuple[str, list]] = []

    async def complete(self, messages, *, purpose, tools=None, json_mode=False):
        self.calls.append((purpose, messages))
        if purpose == "understand":
            return LLMResponse(content=json.dumps(self.intent, ensure_ascii=False))
        if purpose == "suggest_destinations":
            data = {
                "destinations": [{"name": n, "reason": f"{n} подходит"} for n in self.destinations]
            }
            return LLMResponse(content=json.dumps(data, ensure_ascii=False))
        if purpose == "explain":
            if self.explain_fail:
                return LLMResponse(content="не json")
            facts = json.loads(messages[-1]["content"])
            data = {
                "summary": "Сводка",
                "trips": [
                    {
                        "trip_id": t["trip_id"],
                        "why": f"why {t['destination']}",
                        "pros": ["плюс"],
                        "cons": ["минус"],
                    }
                    for t in facts["trips"]
                ],
            }
            return LLMResponse(content=json.dumps(data, ensure_ascii=False))
        if purpose.startswith("react_step"):
            step = self.react_script.pop(0)
            if callable(step):
                step = step(messages)
            return react_response(step)
        raise AssertionError(f"неожиданный purpose {purpose}")


def react_response(step) -> LLMResponse:
    """step: текст или список (имя, аргументы)."""
    if isinstance(step, str):
        return LLMResponse(content=step, message={"role": "assistant", "content": step})
    calls = [
        ToolCall(id=f"c{i}", name=n, arguments=json.dumps(a, ensure_ascii=False))
        for i, (n, a) in enumerate(step)
    ]
    message = {
        "role": "assistant",
        "content": "думаю",
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in calls
        ],
    }
    return LLMResponse(content="думаю", tool_calls=calls, message=message)


def last_tool_result(messages) -> dict:
    tool_messages = [m for m in messages if m["role"] == "tool"]
    return json.loads(tool_messages[-1]["content"])
