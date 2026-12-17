"""Оба пайплайна на подставных LLM и MCP-провайдере."""

import pytest

from tests.fakes import TODAY, FakeLLM, FakeProvider, last_tool_result
from travel_decision.pipelines.factory import build_pipeline
from travel_decision.service.models import SearchLimits, UserIntent

QUERY = (
    "Хочу на три дня из Москвы на ближайшие выходные, двое, до 30 000, у воды, в дороге до 4 часов"
)


def make(kind, llm=None, provider=None, limits=None, events=None):
    llm = llm or FakeLLM()
    provider = provider or FakeProvider()
    pipeline = build_pipeline(
        kind,
        llm=llm,
        provider=provider,
        limits=limits,
        today=lambda: TODAY,
        on_event=events.append if events is not None else None,
    )
    return pipeline, llm, provider


# ---------------------------------------------------------------- workflow


async def test_workflow_finds_trips_and_explains():
    events = []
    pipeline, llm, provider = make("workflow", events=events)
    result = await pipeline.run(QUERY)

    assert result.status == "ok", result.error
    assert result.pipeline == "workflow"
    assert {t.trip.destination for t in result.trips} == {"Казань", "Нижний Новгород"}
    assert all(t.why and t.pros and t.cons for t in result.trips)
    assert result.criteria.departure_date.isoformat() == "2026-12-18"
    assert result.summary == "Сводка"
    # Тула не проходит по бюджету, Ярославль без билетов: проверены все четыре
    assert result.destinations_checked == ["Казань", "Нижний Новгород", "Тула", "Ярославль"]
    assert provider.entered == 1
    m = result.metrics
    assert m.llm_calls == 3 and m.steps == 0  # понять, направления, объяснить
    assert m.trips_valid >= 2
    kinds = {e.kind for e in result.trace}
    assert {"step", "llm", "python"} <= kinds and len(events) == len(result.trace)


async def test_workflow_stops_when_enough_destinations_found():
    world_llm = FakeLLM(destinations=("Казань", "Нижний Новгород", "Казань", "Тула"))
    limits = SearchLimits(max_results=2)
    pipeline, _, provider = make("workflow", llm=world_llm, limits=limits)
    result = await pipeline.run(QUERY)
    assert result.status == "ok"
    assert {c[1] for c in provider.calls} == {"Казань", "Нижний Новгород"}  # Тулу не проверяли


async def test_workflow_respects_mcp_call_budget():
    pipeline, _, provider = make("workflow", limits=SearchLimits(max_mcp_calls=3))
    result = await pipeline.run(QUERY)
    assert len(provider.calls) == 3  # одно направление: 2 транспорта + отель
    assert result.status == "ok" and any("Поиск остановлен" in n for n in result.notes)


async def test_workflow_asks_clarification_without_searching():
    llm = FakeLLM(intent={"origin": "Москва", "duration_days": 3})
    pipeline, _, provider = make("workflow", llm=llm)
    result = await pipeline.run("хочу куда-нибудь")
    assert result.status == "needs_clarification"
    assert "бюджет" in result.clarification and "дату" in result.clarification
    assert provider.calls == [] and result.intent.origin == "Москва"


async def test_explicit_destination_skips_suggestions():
    intent = {
        "origin": "Москва",
        "destination": "Казань",
        "travelers": 2,
        "duration_days": 3,
        "budget_rub": 30000,
        "relative_dates": "nearest_weekend",
    }
    pipeline, llm, provider = make("workflow", llm=FakeLLM(intent=intent))
    result = await pipeline.run("в Казань")
    assert result.status == "ok" and {c[1] for c in provider.calls} == {"Казань"}
    assert "suggest_destinations" not in [p for p, _ in llm.calls]


async def test_no_results_explains_reasons_and_does_not_call_explain():
    llm = FakeLLM(destinations=("Тула", "Ярославль"))
    pipeline, llm, _ = make("workflow", llm=llm)
    result = await pipeline.run(QUERY)
    assert result.status == "no_results" and result.trips == []
    assert any("превышен бюджет" in n for n in result.notes)
    assert "explain" not in [p for p, _ in llm.calls]


async def test_provider_error_is_reported_and_search_continues():
    pipeline, _, _ = make("workflow", provider=FakeProvider(fail_hotels_for=["Казань"]))
    result = await pipeline.run(QUERY)
    assert result.status == "ok"
    assert {t.trip.destination for t in result.trips} == {"Нижний Новгород"}
    assert any(e.name == "provider_error" for e in result.trace)


async def test_explain_failure_still_returns_trips():
    pipeline, _, _ = make("workflow", llm=FakeLLM(explain_fail=True))
    result = await pipeline.run(QUERY)
    assert result.status == "ok" and result.trips and all(t.why is None for t in result.trips)


async def test_llm_failure_becomes_error_result():
    class Broken(FakeLLM):
        async def complete(self, messages, **kw):
            from travel_decision.service.llm import LLMError

            raise LLMError("нет связи")

    result = await make("workflow", llm=Broken())[0].run(QUERY)
    assert result.status == "error" and "нет связи" in result.error
    assert any(e.kind == "error" for e in result.trace)


async def test_followup_merges_previous_intent():
    pipeline, llm, _ = make("workflow")
    prev = UserIntent(origin="Москва", duration_days=3)
    await pipeline.run("бюджет 30000", previous=prev)
    assert "Москва" in llm.calls[0][1][0]["content"]


# ---------------------------------------------------------------- ReAct


def happy_script():
    return [
        [("suggest_destinations", {"count": 2})],
        [
            ("search_transport", {"destination": "Казань"}),
            ("search_hotels", {"destination": "Казань"}),
        ],
        [("build_trips", {"destination": "Казань"})],
        lambda msgs: [
            (
                "finish",
                {
                    "trip_ids": [last_tool_result(msgs)["best"][0]["trip_id"]],
                    "summary": "Казань лучше всего",
                },
            )
        ],
    ]


async def test_react_happy_path():
    llm = FakeLLM(react_script=happy_script())
    pipeline, _, provider = make("react", llm=llm)
    result = await pipeline.run(QUERY)

    assert result.status == "ok", result.error
    assert [t.trip.destination for t in result.trips] == ["Казань"]
    assert result.summary == "Сводка"  # объяснение берётся из того же шага, что и в workflow
    assert result.metrics.steps == 4
    tools = [e.name for e in result.trace if e.kind == "tool"]
    assert tools == [
        "suggest_destinations",
        "search_transport",
        "search_hotels",
        "build_trips",
        "finish",
    ]
    assert {c[1] for c in provider.calls} == {"Казань"}


async def test_react_cannot_use_unknown_destination_or_forbidden_transport():
    intent = {
        "origin": "Москва",
        "travelers": 2,
        "duration_days": 3,
        "budget_rub": 30000,
        "relative_dates": "nearest_weekend",
        "transport_types": ["rail"],
    }
    script = [
        [("search_transport", {"destination": "Сочи"})],
        [("suggest_destinations", {})],
        [("search_transport", {"destination": "Казань", "transport_type": "avia"})],
        [("build_trips", {"destination": "Казань"})],
        [("finish", {"trip_ids": []})],
    ]
    llm = FakeLLM(intent=intent, react_script=script)
    pipeline, _, provider = make("react", llm=llm)
    result = await pipeline.run(QUERY)
    results = [e.data["result"] for e in result.trace if e.kind == "tool"]
    assert "не из списка" in results[0]["error"]
    assert "ограничил транспорт" in results[2]["error"]
    assert "Сначала вызови" in results[3]["error"]
    assert provider.calls == []  # ни одного вызова MCP по запрещённым запросам
    assert result.status == "no_results"


async def test_react_rejects_invented_trip_ids():
    script = happy_script()[:3] + [[("finish", {"trip_ids": ["deadbeef00"], "summary": "выдумал"})]]
    pipeline, _, _ = make("react", llm=FakeLLM(react_script=script))
    result = await pipeline.run(QUERY)
    assert result.status == "no_results" and result.trips == []
    assert any("deadbeef00" in n for n in result.notes) and result.summary == "выдумал"


async def test_react_step_limit_forces_finish_with_best_found():
    script = happy_script()[:3] + [[("search_hotels", {"destination": "Казань"})]]
    limits = SearchLimits(react_max_steps=4)
    pipeline, _, _ = make("react", llm=FakeLLM(react_script=script), limits=limits)
    result = await pipeline.run(QUERY)
    assert result.status == "ok" and result.metrics.steps == 4
    assert any("не завершил поиск" in n for n in result.notes)
    assert any(e.name == "react:forced_finish" for e in result.trace)


async def test_react_text_without_finish_is_nudged_once():
    script = ["Готово!", "Всё ещё без инструмента"]
    pipeline, llm, _ = make("react", llm=FakeLLM(react_script=script))
    result = await pipeline.run(QUERY)
    assert result.metrics.steps == 2
    nudges = [m for m in llm.calls[-1][1] if m["role"] == "user" and "finish" in m["content"]]
    assert len(nudges) == 1


async def test_react_mcp_budget_is_enforced_for_agent():
    script = [
        [("suggest_destinations", {"count": 2})],
        [("search_transport", {"destination": "Казань"})],
        [("search_transport", {"destination": "Нижний Новгород"})],
        [("finish", {"trip_ids": []})],
    ]
    limits = SearchLimits(max_mcp_calls=2)
    pipeline, _, provider = make("react", llm=FakeLLM(react_script=script), limits=limits)
    result = await pipeline.run(QUERY)
    assert len(provider.calls) == 2
    errors = [e.data["result"] for e in result.trace if e.name == "search_transport"]
    assert "Лимит" in errors[1]["error"]


async def test_react_invalid_arguments_json_is_reported_to_model():
    from travel_decision.service.llm import LLMResponse, ToolCall

    class BadArgs(FakeLLM):
        async def complete(self, messages, *, purpose, **kw):
            if purpose == "react_step_1":
                call = ToolCall("c0", "search_hotels", "{не json")
                return LLMResponse(
                    content=None,
                    tool_calls=[call],
                    message={
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c0",
                                "type": "function",
                                "function": {"name": "search_hotels", "arguments": "{не json"},
                            }
                        ],
                    },
                )
            return await super().complete(messages, purpose=purpose, **kw)

    llm = BadArgs(react_script=[[("finish", {"trip_ids": []})]])
    result = await make("react", llm=llm)[0].run(QUERY)
    first = next(e for e in result.trace if e.name == "search_hotels")
    assert "error" in first.data["result"]


@pytest.mark.parametrize("kind", ["workflow", "react"])
async def test_both_pipelines_return_same_shape(kind):
    llm = FakeLLM(react_script=happy_script())
    result = await make(kind, llm=llm)[0].run(QUERY)
    assert (
        result.status == "ok" and result.metrics.mcp_calls == 0
    )  # хук MCP не подключён у подставного провайдера
    assert result.model_dump_json()  # результат сериализуется целиком (для выгрузки из UI)


async def test_react_prompt_states_fixed_conditions():
    llm = FakeLLM(react_script=[[("finish", {"trip_ids": []})]])
    await make("react", llm=llm)[0].run(QUERY)
    system = next(m for p, m in llm.calls if p == "react_step_1")[0]["content"]
    for expected in ("2026-12-18 — 2026-12-20", "путешественников: 2", "30000", "до 240 мин"):
        assert expected in system
