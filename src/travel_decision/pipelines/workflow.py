"""Пайплайн 1: LLM-workflow with tools. Последовательность шагов задана в коде (design, глава 3)."""

from travel_decision.pipelines.base import BasePipeline, SearchOutcome
from travel_decision.service.models import TripStatus, UserIntent
from travel_decision.service.toolkit import BudgetExceeded, TravelToolkit


class WorkflowPipeline(BasePipeline):
    name = "workflow"
    title = "LLM-workflow with tools"

    async def _search(self, toolkit: TravelToolkit, intent: UserIntent) -> SearchOutcome:
        outcome = SearchOutcome()
        self.trace.add("step", "workflow:destinations")
        candidates = await toolkit.suggest_destinations()
        if not candidates:
            outcome.notes.append("Не удалось подобрать направления.")
            return outcome

        for candidate in candidates:
            self.trace.add("step", "workflow:check_destination", {"destination": candidate.name})
            try:
                await toolkit.check_destination(candidate.name)
            except BudgetExceeded as e:
                outcome.notes.append(f"Поиск остановлен: {e}")
                break
            found = {
                t.destination
                for t in toolkit.trips.values()
                if t.status is not TripStatus.NOT_FEASIBLE
            }
            if len(found) >= self.limits.max_results:  # хватает направлений с подходящими поездками
                break
        return outcome
