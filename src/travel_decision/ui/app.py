"""Интерфейс разработчика: запуск одного из двух пайплайнов и просмотр трассировки.

Запуск: uv run streamlit run src/travel_decision/ui/app.py
"""

import asyncio
from decimal import Decimal

import streamlit as st

import travel_decision.pipelines.factory as factory
from travel_decision.service.llm import LLMError
from travel_decision.service.models import (
    PipelineResult,
    RankedTrip,
    SearchLimits,
    TraceEvent,
    TransportOffer,
    TripStatus,
)

TRANSPORT_NAMES = {"avia": "Самолёт", "rail": "Поезд", "bus": "Автобус", "etrain": "Электричка"}
STATUS_LABELS = {
    TripStatus.VALID: "valid: условия выполнены",
    TripStatus.PARTIAL: "partial: данных недостаточно",
    TripStatus.NOT_FEASIBLE: "not_feasible",
}
KIND_LABELS = {
    "step": "шаг",
    "llm": "LLM",
    "tool": "инструмент агента",
    "mcp": "MCP",
    "python": "Python",
    "error": "ошибка",
}
EXAMPLE = (
    "Хочу на три дня из Москвы на ближайшие выходные. Два человека, бюджет до 30 000 рублей. "
    "Интересует красивый исторический город у воды. В дороге не больше четырёх часов."
)


# ----------------------------------------------------------------------------- форматирование


def money(value: Decimal | float | int) -> str:
    return f"{Decimal(value):,.0f}".replace(",", " ") + " ₽"


def duration(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h} ч {m:02d} мин" if h else f"{m} мин"


def offer_line(offer: TransportOffer) -> str:
    name = TRANSPORT_NAMES.get(offer.transport_type, offer.transport_type)
    transfers = max(len(offer.segments) - 1, 0)
    dep, arr = offer.departure_at, offer.arrival_at
    text = (
        f"**{name}** {offer.origin} → {offer.destination}: {dep:%a %d.%m %H:%M} → "
        f"{arr:%d.%m %H:%M}, в пути {duration(offer.duration_minutes)}, {money(offer.total_price)}"
    )
    if transfers:
        text += f", пересадок: {transfers}"
    if offer.price_is_estimate:
        text += " (цена места × число пассажиров)"
    return text


# ----------------------------------------------------------------------------- результат


def render_trip(index: int, ranked: RankedTrip) -> None:
    trip = ranked.trip
    with st.container(border=True):
        st.subheader(f"{index}. {trip.destination}: {money(trip.total_price)}")
        st.caption(
            f"{STATUS_LABELS[trip.status]} · оценка {trip.score} · {trip.score_parts} · "
            f"id {trip.trip_id}"
        )
        if ranked.why:
            st.write(ranked.why)
        st.markdown(f"Туда. {offer_line(trip.forth)}")
        st.markdown(f"Обратно. {offer_line(trip.back)}")
        st.markdown(
            f"**Отель** {trip.hotel.hotel_name}: {trip.hotel.check_in:%d.%m} — "
            f"{trip.hotel.check_out:%d.%m} ({trip.hotel.nights} ноч.), "
            f"{money(trip.hotel.total_price)}"
        )
        pros, cons = st.columns(2)
        pros.markdown("\n".join(f"+ {p}" for p in ranked.pros) or "")
        cons.markdown("\n".join(f"− {c}" for c in ranked.cons) or "")
        for issue in trip.issues:
            st.warning(issue.message) if issue.severity == "warning" else st.error(issue.message)

        if st.button("Выбрать этот вариант", key=f"select_{trip.trip_id}"):
            st.session_state.selected_trip = trip.trip_id
        if st.session_state.get("selected_trip") == trip.trip_id:
            st.success(
                "Вариант выбран. Покупку и бронирование вы выполняете сами на сайте поставщика."
            )
            for label, offer in (
                ("Билет туда", trip.forth),
                ("Билет обратно", trip.back),
                ("Отель", trip.hotel),
            ):
                st.markdown(
                    f"- {label}: [{offer.source_url}]({offer.source_url}) "
                    f"(данные от {offer.retrieved_at:%H:%M:%S})"
                )


def render_result(result: PipelineResult) -> None:
    banner = {
        "ok": st.success,
        "no_results": st.warning,
        "needs_clarification": st.info,
        "error": st.error,
    }[result.status]
    banner(
        {
            "ok": f"Найдено вариантов: {len(result.trips)}",
            "no_results": "Подходящих поездок не найдено",
            "needs_clarification": result.clarification or "",
            "error": result.error or "",
        }[result.status]
    )
    if result.status == "needs_clarification":
        st.caption("Ответьте в поле запроса: следующий запуск дополнит уже понятые параметры.")
    if result.criteria:
        c = result.criteria
        st.caption(
            f"Условия: {c.origin}, {c.departure_date:%d.%m.%Y} — {c.return_date:%d.%m.%Y}, "
            f"{c.travelers} чел., бюджет {money(c.budget_rub)}, "
            f"дорога {f'до {c.max_travel_minutes} мин' if c.max_travel_minutes else 'без лимита'}"
        )
    if result.summary:
        st.write(result.summary)
    for i, ranked in enumerate(result.trips, 1):
        render_trip(i, ranked)
    for note in result.notes:
        st.caption(f"• {note}")


def render_trace(result: PipelineResult) -> None:
    kinds = st.multiselect(
        "Типы событий",
        list(KIND_LABELS),
        default=list(KIND_LABELS),
        format_func=KIND_LABELS.get,
        key="trace_kinds",
    )
    events = [e for e in result.trace if e.kind in kinds]
    st.caption(f"События: {len(events)} из {len(result.trace)}")
    for e in events:
        took = f" · {e.duration_ms} мс" if e.duration_ms is not None else ""
        label = f"{e.t_ms / 1000:6.2f} с · {KIND_LABELS[e.kind]} · {e.name}{took}"
        with st.expander(("❌ " if e.kind == "error" else "") + label):
            st.json(e.data, expanded=1)


def render_metrics(result: PipelineResult) -> None:
    m = result.metrics
    cols = st.columns(4)
    cols[0].metric("Время, с", m.elapsed_s)
    cols[1].metric("Вызовов LLM", m.llm_calls)
    cols[2].metric("Токены (вход/выход)", f"{m.prompt_tokens}/{m.completion_tokens}")
    cols[3].metric("Вызовов MCP (ошибок)", f"{m.mcp_calls} ({m.mcp_errors})")
    cols = st.columns(4)
    cols[0].metric("Направлений проверено", m.destinations_checked)
    cols[1].metric("Поездок собрано", m.trips_built)
    cols[2].metric("Из них valid", m.trips_valid)
    cols[3].metric("Ходов ReAct", m.steps)
    st.caption("Проверенные направления: " + (", ".join(result.destinations_checked) or "нет"))


def render_history() -> None:
    runs = st.session_state.get("runs", [])
    if not runs:
        return
    st.subheader("История запусков")
    st.caption("Сравнивайте пайплайны на одном и том же запросе. Сброс: кнопка в боковой панели.")
    st.dataframe(runs, hide_index=True)


# ----------------------------------------------------------------------------- запуск


def run_pipeline(kind: str, query: str, limits: SearchLimits, previous) -> PipelineResult:
    title = factory.PIPELINES[kind].title
    with st.status(f"Выполняется: {title}", expanded=True) as status:

        def on_event(event: TraceEvent) -> None:
            st.caption(f"{event.t_ms / 1000:6.2f} с · {KIND_LABELS[event.kind]} · {event.name}")

        pipeline = factory.build_pipeline(kind, limits=limits, on_event=on_event)
        result = asyncio.run(pipeline.run(query, previous=previous))
        status.update(
            label=f"{title}: {result.status}, {result.metrics.elapsed_s} с",
            state="error" if result.status == "error" else "complete",
            expanded=False,
        )
    return result


def remember(result: PipelineResult) -> None:
    ss = st.session_state
    ss.last_result = result
    ss.selected_trip = None
    ss.pending_intent = result.intent if result.status == "needs_clarification" else None
    m = result.metrics
    ss.setdefault("runs", []).append(
        {
            "#": len(ss.runs) + 1,
            "пайплайн": result.pipeline,
            "запрос": result.query[:50],
            "статус": result.status,
            "вариантов": len(result.trips),
            "время, с": m.elapsed_s,
            "LLM": m.llm_calls,
            "токены": m.prompt_tokens + m.completion_tokens,
            "MCP": m.mcp_calls,
            "направлений": m.destinations_checked,
            "valid": m.trips_valid,
            "ходов": m.steps,
        }
    )


def main() -> None:
    st.set_page_config(page_title="Travel Decision Agent (dev)", layout="wide")
    st.title("Travel Decision Agent: интерфейс разработчика")
    st.caption(
        "Сравнение пайплайнов: LLM-workflow with tools и ReAct-агент. Ничего не бронируется."
    )
    ss = st.session_state
    ss.setdefault("last_result", None)
    ss.setdefault("pending_intent", None)

    with st.sidebar:
        kind = st.radio(
            "Пайплайн",
            list(factory.PIPELINES),
            key="pipeline",
            format_func=lambda k: factory.PIPELINES[k].title,
        )
        st.subheader("Лимиты запуска")
        limits = SearchLimits(
            max_destinations=st.slider("Направлений (максимум)", 1, 10, 5),
            max_mcp_calls=st.slider("Вызовов MCP (максимум)", 1, 100, 30),
            max_results=st.slider("Вариантов в ответе", 1, 5, 3),
            react_max_steps=st.slider("Ходов ReAct (максимум)", 1, 30, 10),
            default_transport_types=st.multiselect(
                "Транспорт, если не указан в запросе",
                ["any", "avia", "rail", "bus", "etrain"],
                default=["any"],
                help="any: один вызов search_multitransport вместо отдельных видов",
            )
            or ["any"],
        )
        continue_prev = False
        if ss.pending_intent is not None:
            continue_prev = st.checkbox(
                "Ответ на уточняющий вопрос", value=True, key="continue_prev"
            )
        if st.button("Очистить историю", key="clear"):
            ss.runs, ss.last_result, ss.pending_intent, ss.selected_trip = [], None, None, None
            st.rerun()

    query = st.text_area("Запрос", value="", placeholder=EXAMPLE, height=110, key="query")
    if st.button("Найти", type="primary", key="run", disabled=False):
        text = query.strip() or EXAMPLE
        try:
            result = run_pipeline(kind, text, limits, ss.pending_intent if continue_prev else None)
        except LLMError as e:  # например, не задан ключ
            st.error(str(e))
        else:
            remember(result)
            st.rerun()  # перерисовать страницу уже с новым состоянием (боковая панель, история)

    result: PipelineResult | None = ss.last_result
    if result is None:
        st.info("Введите запрос (или оставьте поле пустым для примера) и нажмите «Найти».")
    else:
        tab_result, tab_trace, tab_metrics, tab_json = st.tabs(
            ["Результат", f"Трассировка ({len(result.trace)})", "Метрики", "JSON"]
        )
        with tab_result:
            render_result(result)
        with tab_trace:
            render_trace(result)
        with tab_metrics:
            render_metrics(result)
        with tab_json:
            st.download_button(
                "Скачать JSON",
                result.model_dump_json(indent=2),
                file_name=f"run_{result.request_id}.json",
                mime="application/json",
            )
            st.json(result.model_dump(mode="json"), expanded=1)
    render_history()


main()
