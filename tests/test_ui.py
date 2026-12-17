"""Дымовой тест интерфейса: Streamlit AppTest с подставными LLM и MCP."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import travel_decision.pipelines.factory as factory
from tests.fakes import TODAY, FakeLLM, FakeProvider
from tests.test_pipelines import QUERY, happy_script

APP = str(Path(__file__).resolve().parents[1] / "src/travel_decision/ui/app.py")


@pytest.fixture
def patched(monkeypatch):
    real = factory.build_pipeline

    def fake_build(kind, **kw):
        llm = FakeLLM(react_script=happy_script())
        return real(kind, llm=llm, provider=FakeProvider(), today=lambda: TODAY, **kw)

    monkeypatch.setattr(factory, "build_pipeline", fake_build)


def run_query(at, kind):
    at.radio(key="pipeline").set_value(kind)
    at.text_area(key="query").input(QUERY)
    at.button(key="run").click()
    return at.run()


@pytest.mark.parametrize("kind", ["workflow", "react"])
def test_run_and_select_trip(patched, kind):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at = run_query(at, kind)
    assert not at.exception, at.exception
    assert at.success and "Найдено вариантов" in at.success[0].value
    assert [t.label for t in at.tabs][0] == "Результат" and at.tabs[1].label.startswith(
        "Трассировка"
    )

    select = next(b for b in at.button if b.key and b.key.startswith("select_"))
    select.click()
    at = at.run()
    assert not at.exception
    assert any("Вариант выбран" in s.value for s in at.success)
    assert any("avia.tutu.ru" in m.value for m in at.markdown)


def test_history_collects_both_pipelines(patched):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = run_query(at, "workflow")
    at = run_query(at, "react")
    assert not at.exception
    rows = at.dataframe[0].value
    assert list(rows["пайплайн"]) == ["workflow", "react"]


def test_clarification_flow_keeps_pending_intent(monkeypatch):
    real = factory.build_pipeline
    llm = FakeLLM(intent={"origin": "Москва", "duration_days": 3})
    monkeypatch.setattr(
        factory,
        "build_pipeline",
        lambda kind, **kw: real(kind, llm=llm, provider=FakeProvider(), today=lambda: TODAY, **kw),
    )
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = run_query(at, "workflow")
    assert not at.exception and at.info
    assert any("Уточните" in i.value for i in at.info)
    assert at.checkbox(key="continue_prev").value is True


def test_missing_api_key_shows_error(monkeypatch):
    from travel_decision.service.llm import LLMError

    def boom(kind, **kw):
        raise LLMError("Не задан DEEPSEEK_API_KEY (файл .env)")

    monkeypatch.setattr(factory, "build_pipeline", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = run_query(at, "workflow")
    assert any("DEEPSEEK_API_KEY" in e.value for e in at.error)
