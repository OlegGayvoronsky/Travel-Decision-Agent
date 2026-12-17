"""Набор инструментов поиска. Общий для обоих пайплайнов.

Workflow вызывает методы в заранее заданном порядке, ReAct-агент выбирает их сам.
Условия поиска (даты, бюджет, число людей, лимит дороги) зафиксированы в `criteria`
и не передаются инструментам аргументами, поэтому LLM не может их изменить.
"""

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from travel_decision.adapters.mcp.base import Leg, TransportType, TravelProvider
from travel_decision.adapters.mcp.errors import AdapterError
from travel_decision.service.destinations import DestinationSource
from travel_decision.service.models import (
    DestinationCandidate,
    HotelOffer,
    SearchCriteria,
    SearchLimits,
    TransportOffer,
    Trip,
    TripStatus,
)
from travel_decision.service.ranking import rank_trips
from travel_decision.service.trace import Trace
from travel_decision.service.trips import build_trips

TRANSPORT_VALUES = [t.value for t in TransportType]


class BudgetExceeded(Exception):
    """Исчерпан лимит вызовов MCP."""


class ToolInputError(Exception):
    """Недопустимые аргументы инструмента (понятное сообщение возвращается агенту)."""


@dataclass
class DestinationState:
    candidate: DestinationCandidate
    forth: dict[str, TransportOffer] = field(default_factory=dict)
    back: dict[str, TransportOffer] = field(default_factory=dict)
    hotels: dict[str, HotelOffer] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    transport_searched: set[str] = field(default_factory=set)
    hotels_searched: bool = False
    trips: list[Trip] = field(default_factory=list)


class TravelToolkit:
    def __init__(
        self,
        *,
        provider: TravelProvider,
        criteria: SearchCriteria,
        limits: SearchLimits,
        trace: Trace,
        destination_source: DestinationSource,
        explicit_destination: str | None = None,
        default_transport_types: Sequence[str] = ("any",),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self.provider = provider
        self.criteria = criteria
        self.limits = limits
        self.trace = trace
        self.source = destination_source
        self.explicit_destination = explicit_destination
        self.default_transport_types = list(default_transport_types)
        self.clock = clock
        self.mcp_calls = 0
        self.states: dict[str, DestinationState] = {}
        self.trips: dict[str, Trip] = {}

    # ------------------------------------------------------------------ направления

    def _register(self, candidate: DestinationCandidate) -> DestinationState:
        key = candidate.name.casefold()
        return self.states.setdefault(key, DestinationState(candidate))

    def _state(self, destination: str) -> DestinationState:
        state = self.states.get(destination.strip().casefold())
        if state is None:
            known = [s.candidate.name for s in self.states.values()]
            raise ToolInputError(
                f"Направление «{destination}» не из списка. Используй названия из "
                f"suggest_destinations: {known or 'сначала вызови suggest_destinations'}."
            )
        return state

    @property
    def destinations_left(self) -> int:
        return max(self.limits.max_destinations - len(self.states), 0)

    async def suggest_destinations(self, count: int | None = None) -> list[DestinationCandidate]:
        """Новые направления для проверки. Если пользователь назвал город, возвращает только его."""
        if self.explicit_destination:
            state = self._register(
                DestinationCandidate(name=self.explicit_destination, source="user")
            )
            return [state.candidate]
        want = min(count or self.destinations_left, self.destinations_left)
        if want <= 0:
            return []
        found = await self.source.suggest(
            self.criteria, want, exclude=[s.candidate.name for s in self.states.values()]
        )
        found = [c for c in found if c.name.casefold() not in self.states][:want]
        for candidate in found:
            self._register(candidate)
        self.trace.add(
            "python",
            "destinations",
            {
                "source": type(self.source).__name__,
                "names": [c.name for c in found],
                "reasons": {c.name: c.reason for c in found},
            },
        )
        return found

    # ------------------------------------------------------------------ MCP

    def _spend(self, calls: int) -> None:
        if self.mcp_calls + calls > self.limits.max_mcp_calls:
            raise BudgetExceeded(
                f"Лимит вызовов MCP: {self.mcp_calls} из {self.limits.max_mcp_calls}, "
                f"для операции нужно ещё {calls}."
            )
        self.mcp_calls += calls

    def _types_for(self, requested: str | None) -> list[str]:
        allowed = self.criteria.transport_types
        if requested:
            if requested not in TRANSPORT_VALUES:
                raise ToolInputError(
                    f"Неизвестный вид транспорта {requested!r}: {TRANSPORT_VALUES}."
                )
            if allowed and requested not in allowed:
                raise ToolInputError(
                    f"Пользователь ограничил транспорт: {allowed}. Другие виды искать нельзя."
                )
            return [requested]
        return list(allowed or self.default_transport_types)

    async def _run_transport(self, state: DestinationState, types: list[str]) -> None:
        request = self.criteria.for_destination(state.candidate.name)

        async def one(ttype: str, leg: Leg) -> None:
            try:
                offers = await self.provider.search_transport(request, leg, TransportType(ttype))
            except AdapterError as e:
                self._provider_error(state, f"transport:{ttype}:{leg.value}", e)
                return
            target = state.forth if leg is Leg.FORTH else state.back
            for offer in offers:
                target.setdefault(offer.offer_id, offer)

        await asyncio.gather(*(one(t, leg) for t in types for leg in (Leg.FORTH, Leg.BACK)))
        state.transport_searched.update(types)

    async def _run_hotels(self, state: DestinationState) -> None:
        request = self.criteria.for_destination(state.candidate.name)
        try:
            offers = await self.provider.search_hotels(request)
        except AdapterError as e:
            self._provider_error(state, "hotels", e)
        else:
            for offer in offers:
                state.hotels.setdefault(offer.offer_id, offer)
        state.hotels_searched = True

    def _provider_error(self, state: DestinationState, where: str, error: Exception) -> None:
        message = f"{where}: {error}"
        state.errors.append(message)
        self.trace.add(
            "error",
            "provider_error",
            {"destination": state.candidate.name, "where": where, "error": str(error)},
        )

    async def search_transport(self, destination: str, transport_type: str | None = None) -> dict:
        """Транспорт туда и обратно (2 вызова MCP на каждый вид транспорта)."""
        state = self._state(destination)
        types = [t for t in self._types_for(transport_type) if t not in state.transport_searched]
        skipped: list[str] = []
        if types:
            affordable = (self.limits.max_mcp_calls - self.mcp_calls) // 2
            if affordable <= 0:
                raise BudgetExceeded("Лимит вызовов MCP исчерпан.")
            types, skipped = types[:affordable], types[affordable:]
            self._spend(2 * len(types))
            await self._run_transport(state, types)
        summary = self._transport_summary(state)
        if skipped:
            summary["skipped_by_budget"] = skipped
        return summary

    async def search_hotels(self, destination: str) -> dict:
        state = self._state(destination)
        if not state.hotels_searched:
            self._spend(1)
            await self._run_hotels(state)
        return self._hotels_summary(state)

    async def check_destination(self, destination: str) -> list[Trip]:
        """Для workflow: транспорт и отели параллельно, затем сборка и проверка поездок."""
        state = self._state(destination)
        types = [t for t in self._types_for(None) if t not in state.transport_searched]
        need = 2 * len(types) + (0 if state.hotels_searched else 1)
        self._spend(need)
        jobs = []
        if types:
            jobs.append(self._run_transport(state, types))
        if not state.hotels_searched:
            jobs.append(self._run_hotels(state))
        await asyncio.gather(*jobs)
        return self.build_trips(destination)

    # ------------------------------------------------------------------ сборка

    def build_trips(self, destination: str) -> list[Trip]:
        state = self._state(destination)
        request = self.criteria.for_destination(state.candidate.name)
        trips, excluded = build_trips(
            request,
            list(state.forth.values()),
            list(state.back.values()),
            list(state.hotels.values()),
            self.clock(),
        )
        state.trips = trips
        for trip in trips:
            self.trips[trip.trip_id] = trip

        by_status = Counter(t.status.value for t in trips)
        issue_codes = Counter(i.code for t in trips for i in t.issues if i.severity == "error")
        m = self.trace.metrics
        m.destinations_checked = len(
            [s for s in self.states.values() if s.transport_searched or s.hotels_searched]
        )
        m.trips_built = len(self.trips)
        m.trips_valid = sum(t.status is TripStatus.VALID for t in self.trips.values())
        self.trace.add(
            "python",
            "build_trips",
            {
                "destination": state.candidate.name,
                "offers": {
                    "forth": len(state.forth),
                    "back": len(state.back),
                    "hotels": len(state.hotels),
                },
                "excluded_transport": dict(Counter(e["reason"] for e in excluded)),
                "trips_by_status": dict(by_status),
                "violations": dict(issue_codes),
            },
        )
        return trips

    def ranked(self, trip_ids: Sequence[str] | None = None) -> list[Trip]:
        pool = (
            [self.trips[i] for i in trip_ids if i in self.trips]
            if trip_ids is not None
            else list(self.trips.values())
        )
        return rank_trips(pool, self.criteria)

    def rejection_reasons(self) -> dict[str, int]:
        """Почему поездки не подошли: число нарушений по типам (для объяснения «нет вариантов»)."""
        return dict(
            Counter(
                i.code
                for t in self.trips.values()
                if t.status is TripStatus.NOT_FEASIBLE
                for i in t.issues
                if i.severity == "error"
            )
        )

    # ------------------------------------------------------------------ сводки для LLM

    @staticmethod
    def _side(offers: dict[str, TransportOffer]) -> dict[str, Any]:
        if not offers:
            return {"found": 0}
        values = list(offers.values())
        cheapest = min(values, key=lambda o: o.total_price)
        fastest = min(values, key=lambda o: o.duration_minutes)

        def brief(o: TransportOffer) -> dict:
            return {
                "price_rub": str(o.total_price),
                "minutes": o.duration_minutes,
                "type": o.transport_type,
            }

        return {"found": len(values), "cheapest": brief(cheapest), "fastest": brief(fastest)}

    def _transport_summary(self, state: DestinationState) -> dict:
        return {
            "destination": state.candidate.name,
            "searched_types": sorted(state.transport_searched),
            "forth": self._side(state.forth),
            "back": self._side(state.back),
            "errors": state.errors[-3:],
        }

    def _hotels_summary(self, state: DestinationState) -> dict:
        hotels = list(state.hotels.values())
        out: dict[str, Any] = {
            "destination": state.candidate.name,
            "found": len(hotels),
            "errors": state.errors[-3:],
        }
        if hotels:
            cheapest = min(hotels, key=lambda h: h.total_price)
            out["cheapest"] = {"name": cheapest.hotel_name, "price_rub": str(cheapest.total_price)}
        return out

    @staticmethod
    def violations(trips: list[Trip]) -> dict[str, int]:
        """Какие обязательные условия нарушены и сколько раз (чтобы агент видел причину отказа)."""
        return dict(Counter(i.code for t in trips for i in t.issues if i.severity == "error"))

    def trips_summary(self, trips: list[Trip], limit: int = 5) -> list[dict]:
        ranked = rank_trips(trips, self.criteria)[:limit]
        return [
            {
                "trip_id": t.trip_id,
                "status": t.status.value,
                "total_price_rub": str(t.total_price),
                "travel_minutes": t.total_travel_minutes,
                "transport": [t.forth.transport_type, t.back.transport_type],
                "warnings": [i.code for i in t.issues],
                "score": t.score,
            }
            for t in ranked
        ]
