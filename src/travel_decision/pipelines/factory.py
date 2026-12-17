from collections.abc import Callable
from datetime import date

from travel_decision.adapters.mcp.base import TravelProvider
from travel_decision.adapters.mcp.registry import build_provider
from travel_decision.config import Settings
from travel_decision.config import settings as default_settings
from travel_decision.pipelines.base import BasePipeline
from travel_decision.pipelines.react import ReactPipeline
from travel_decision.pipelines.workflow import WorkflowPipeline
from travel_decision.service.destinations import DestinationSource, LLMDestinationSource
from travel_decision.service.llm import LLM, DeepSeekLLM, TracedLLM
from travel_decision.service.models import SearchLimits, TraceEvent
from travel_decision.service.trace import Trace

PIPELINES: dict[str, type[BasePipeline]] = {
    WorkflowPipeline.name: WorkflowPipeline,
    ReactPipeline.name: ReactPipeline,
}


def build_pipeline(
    kind: str,
    *,
    limits: SearchLimits | None = None,
    settings: Settings | None = None,
    on_event: Callable[[TraceEvent], None] | None = None,
    llm: LLM | None = None,
    provider: TravelProvider | None = None,
    destination_source: DestinationSource | None = None,
    today: Callable[[], date] = date.today,
) -> BasePipeline:
    """Собрать пайплайн на один запуск (трассировка и MCP-соединение у каждого запуска свои).

    llm / provider / destination_source можно подменить (тесты).
    """
    if kind not in PIPELINES:
        raise ValueError(f"Неизвестный пайплайн {kind!r}. Есть: {sorted(PIPELINES)}")
    settings = settings or default_settings
    trace = Trace(on_event)
    traced = TracedLLM(llm or DeepSeekLLM(settings), trace)
    if provider is None:
        provider = build_provider("tutu", settings)
        client = getattr(provider, "client", None)
        if client is not None:
            client.on_call = trace.mcp_hook
    return PIPELINES[kind](
        llm=traced,
        provider=provider,
        destination_source=destination_source or LLMDestinationSource(traced),
        limits=limits or SearchLimits(),
        trace=trace,
        today=today,
    )
