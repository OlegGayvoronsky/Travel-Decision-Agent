"""Общий каркас запуска.

Понять запрос, проверить условия, поиск (у каждого пайплайна свой), ранжирование, объяснение.
"""

import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from travel_decision.adapters.mcp.base import TravelProvider
from travel_decision.service.dates import clarification_question, resolve
from travel_decision.service.destinations import DestinationSource
from travel_decision.service.explain import explain
from travel_decision.service.llm import LLM, LLMError
from travel_decision.service.models import (
    PipelineResult,
    RankedTrip,
    SearchLimits,
    UserIntent,
)
from travel_decision.service.ranking import select_top
from travel_decision.service.toolkit import TravelToolkit
from travel_decision.service.trace import Trace
from travel_decision.service.understanding import understand

REJECTION_TEXT = {
    "over_budget": "превышен бюджет",
    "too_long": "дорога дольше допустимой",
    "date_mismatch": "не совпали даты",
    "timeline": "обратный транспорт раньше прибытия",
    "late_arrival": "прибытие после выезда из отеля",
    "travelers_mismatch": "не совпало число путешественников",
}
FOOTNOTE = (
    "Багаж, питание и дополнительные сборы не учтены. "
    "Цены и наличие могут измениться: проверьте на сайте поставщика."
)


@dataclass
class SearchOutcome:
    # None: показать лучшие из всех собранных поездок; список: только выбранные (ReAct)
    chosen_ids: list[str] | None = None
    notes: list[str] = field(default_factory=list)
    agent_summary: str | None = None


class BasePipeline(ABC):
    name: str
    title: str

    def __init__(
        self,
        *,
        llm: LLM,
        provider: TravelProvider,
        destination_source: DestinationSource,
        limits: SearchLimits,
        trace: Trace,
        today: Callable[[], date] = date.today,
    ):
        self.llm = llm
        self.provider = provider
        self.destination_source = destination_source
        self.limits = limits
        self.trace = trace
        self.today = today

    @abstractmethod
    async def _search(self, toolkit: TravelToolkit, intent: UserIntent) -> SearchOutcome: ...

    async def run(self, query: str, previous: UserIntent | None = None) -> PipelineResult:
        request_id = uuid.uuid4().hex[:8]
        result = PipelineResult(
            request_id=request_id, pipeline=self.name, query=query, status="error"
        )
        self.trace.add(
            "step",
            "request",
            {
                "request_id": request_id,
                "pipeline": self.name,
                "query": query,
                "limits": self.limits,
            },
        )
        try:
            await self._run(result, query, previous)
        except (LLMError, ValueError) as e:
            result.status, result.error = "error", str(e)
            self.trace.add("error", "run", {"error": str(e)})
        except Exception as e:  # интерфейс разработчика должен показать ошибку, а не упасть
            result.status, result.error = "error", f"{type(e).__name__}: {e}"
            self.trace.add("error", "run", {"error": repr(e)})
        result.metrics = self.trace.finish()
        result.trace = self.trace.events
        return result

    async def _run(self, result: PipelineResult, query: str, previous: UserIntent | None) -> None:
        today = self.today()
        with self.trace.span("step", "understand", {"today": today}) as out:
            intent = await understand(self.llm, query, today, previous)
            resolution = resolve(intent, today)
            out.update(
                intent=resolution.intent,
                missing=resolution.missing,
                problems=resolution.problems,
                assumptions=resolution.assumptions,
            )
        result.intent = resolution.intent
        result.notes += resolution.assumptions

        if not resolution.ok:
            result.status = "needs_clarification"
            result.clarification = clarification_question(resolution)
            return
        criteria = resolution.criteria
        result.criteria = criteria

        async with self.provider:
            toolkit = TravelToolkit(
                provider=self.provider,
                criteria=criteria,
                limits=self.limits,
                trace=self.trace,
                destination_source=self.destination_source,
                explicit_destination=resolution.intent.destination,
                default_transport_types=self.limits.default_transport_types,
            )
            with self.trace.span("step", f"{self.name}:search") as out:
                outcome = await self._search(toolkit, resolution.intent)
                out["mcp_calls"] = toolkit.mcp_calls
            result.destinations_checked = [
                s.candidate.name
                for s in toolkit.states.values()
                if s.transport_searched or s.hotels_searched
            ]
            result.notes += outcome.notes

            with self.trace.span("python", "rank") as out:
                ranked = toolkit.ranked(outcome.chosen_ids)
                top = select_top(ranked, self.limits.max_results)
                out.update(
                    candidates=len(ranked),
                    selected=[
                        {
                            "trip_id": t.trip_id,
                            "destination": t.destination,
                            "status": t.status.value,
                            "score": t.score,
                            "parts": t.score_parts,
                        }
                        for t in top
                    ],
                )

            if not top:
                result.status = "no_results"
                reasons = toolkit.rejection_reasons()
                if reasons:
                    text = ", ".join(f"{REJECTION_TEXT.get(k, k)}: {v}" for k, v in reasons.items())
                    result.notes.append(f"Собранные поездки не подошли ({text}).")
                for state in toolkit.states.values():
                    if state.errors:
                        result.notes.append(f"{state.candidate.name}: {state.errors[0]}")
                result.summary = outcome.agent_summary
                return

            explanation = None
            try:
                explanation = await explain(self.llm, criteria, top)
            except LLMError as e:
                result.notes.append(f"Объяснение недоступно: {e}")
            result.status = "ok"
            result.summary = (explanation.summary if explanation else None) or outcome.agent_summary
            items = explanation.items if explanation else {}
            result.trips = [
                RankedTrip(
                    trip=t,
                    why=items[t.trip_id].why if t.trip_id in items else None,
                    pros=items[t.trip_id].pros if t.trip_id in items else [],
                    cons=items[t.trip_id].cons if t.trip_id in items else [],
                )
                for t in top
            ]
            result.notes.append(FOOTNOTE)
