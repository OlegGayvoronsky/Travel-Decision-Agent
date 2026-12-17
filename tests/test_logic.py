"""Даты, проверки поездок, ранжирование, понимание запроса."""

from datetime import date
from decimal import Decimal

import pytest

from tests.fakes import FRI, NOW, SUN, TODAY, FakeLLM, hotel, transport
from travel_decision.adapters.mcp.base import Leg
from travel_decision.service.dates import clarification_question, next_weekday, resolve
from travel_decision.service.llm import LLMError, LLMResponse
from travel_decision.service.models import SearchCriteria, TripStatus, UserIntent
from travel_decision.service.ranking import rank_trips, select_top
from travel_decision.service.trips import build_trips, check_trip
from travel_decision.service.understanding import understand


def criteria(**kw) -> SearchCriteria:
    base = dict(
        origin="Москва",
        travelers=2,
        duration_days=3,
        budget_rub=Decimal("30000"),
        max_travel_minutes=240,
        departure_date=FRI,
        return_date=SUN,
    )
    return SearchCriteria(**{**base, **kw})


# ---------------------------------------------------------------- даты


def test_next_weekday_is_strictly_after_today():
    assert next_weekday(date(2026, 12, 16), 4) == date(2026, 12, 18)  # среда -> пятница
    assert next_weekday(date(2026, 12, 18), 4) == date(2026, 12, 25)  # пятница -> следующая


def test_nearest_weekend_three_days_starts_friday():
    res = resolve(
        UserIntent(
            origin="Москва", duration_days=3, budget_rub=30000, relative_dates="nearest_weekend"
        ),
        TODAY,
    )
    assert res.ok
    assert (res.criteria.departure_date, res.criteria.return_date) == (FRI, SUN)
    assert res.criteria.travelers == 1 and any("считаем 1" in a for a in res.assumptions)


def test_nearest_weekend_short_trip_starts_saturday():
    res = resolve(
        UserIntent(
            origin="Москва", duration_days=2, budget_rub=1000, relative_dates="nearest_weekend"
        ),
        TODAY,
    )
    assert res.criteria.departure_date == date(2026, 12, 19)
    assert res.criteria.return_date == date(2026, 12, 20)


def test_explicit_dates_define_duration():
    res = resolve(
        UserIntent(origin="Москва", budget_rub=1000, departure_date=FRI, return_date=SUN), TODAY
    )
    assert res.criteria.duration_days == 3


def test_missing_fields_produce_question():
    res = resolve(UserIntent(duration_days=3), TODAY)
    assert not res.ok
    assert set(res.missing) >= {"дату отправления", "город отправления"}
    assert "Уточните" in clarification_question(res)


@pytest.mark.parametrize(
    "intent",
    [
        UserIntent(origin="М", budget_rub=1, departure_date=date(2026, 12, 1), duration_days=3),
        UserIntent(origin="М", budget_rub=1, departure_date=FRI, return_date=FRI),
        UserIntent(origin="М", budget_rub=1, departure_date=FRI, duration_days=1),
    ],
)
def test_bad_dates_are_rejected(intent):
    res = resolve(intent, TODAY)
    assert not res.ok and res.problems


# ---------------------------------------------------------------- проверки поездок


def request(**kw):
    return criteria(**kw).for_destination("Казань")


def trip_parts(price_f="6000", price_b="6000", price_h="8000"):
    return (
        transport("Казань", FRI, 8, 90, price_f),
        transport("Москва", SUN, 18, 90, price_b, origin="Казань", leg=Leg.BACK),
        hotel("Казань", price_h),
    )


def test_valid_trip_total_is_decimal_sum():
    total, currency, issues = check_trip(request(), *trip_parts(), NOW)
    assert (total, currency) == (Decimal("20000"), "RUB")
    assert not [i for i in issues if i.severity == "error"]


def test_over_budget_is_not_feasible():
    [trip], _ = build_trips(request(budget_rub=Decimal("15000")), *[[p] for p in trip_parts()], NOW)
    assert trip.status is TripStatus.NOT_FEASIBLE
    assert "over_budget" in {i.code for i in trip.issues}


def test_return_before_arrival_is_rejected():
    forth = transport("Казань", FRI, 8, 90, "100")
    back = transport("Москва", FRI, 9, 90, "100", origin="Казань", leg=Leg.BACK)
    total, _, issues = check_trip(request(), forth, back, hotel("Казань", "100"), NOW)
    assert {"timeline", "date_mismatch"} <= {i.code for i in issues}


def test_too_long_offers_are_excluded_before_building():
    long_forth = transport("Казань", FRI, 8, 500, "100")
    trips, excluded = build_trips(
        request(), [long_forth], [trip_parts()[1]], [trip_parts()[2]], NOW
    )
    assert trips == [] and excluded[0]["reason"] == "too_long"


def test_stale_data_gives_warning_only():
    later = NOW.replace(day=17)
    _, _, issues = check_trip(request(), *trip_parts(), later)
    assert "stale" in {i.code for i in issues} and not [i for i in issues if i.severity == "error"]


def test_rank_orders_valid_first_and_skips_infeasible():
    cheap = build_trips(request(), *[[p] for p in trip_parts("3000", "3000", "4000")], NOW)[0][0]
    pricey = build_trips(request(), *[[p] for p in trip_parts("7000", "7000", "9000")], NOW)[0][0]
    bad = build_trips(request(budget_rub=Decimal("1")), *[[p] for p in trip_parts()], NOW)[0][0]
    ranked = rank_trips([pricey, bad, cheap], criteria())
    assert [t.trip_id for t in ranked] == [cheap.trip_id, pricey.trip_id]
    assert ranked[0].score > ranked[1].score


def test_select_top_prefers_distinct_destinations():
    def trip(dest, price):
        f = transport(dest, FRI, 8, 90, price)
        b = transport("Москва", SUN, 18, 90, price, origin=dest, leg=Leg.BACK)
        return build_trips(criteria().for_destination(dest), [f], [b], [hotel(dest, "1000")], NOW)[
            0
        ][0]

    ranked = rank_trips(
        [trip("A", "1000"), trip("A", "1100"), trip("A", "1200"), trip("B", "3000")], criteria()
    )
    top = select_top(ranked, 3)
    assert [t.destination for t in top][:2] == ["A", "B"] and len(top) == 3


# ---------------------------------------------------------------- понимание запроса


async def test_understand_retries_on_invalid_json_then_succeeds():
    class Flaky(FakeLLM):
        n = 0

        async def complete(self, messages, **kw):
            self.n += 1
            if self.n == 1:
                return LLMResponse(content='{"travelers": 0}')  # не проходит ge=1
            return await super().complete(messages, **kw)

    llm = Flaky()
    intent = await understand(llm, "хочу в поездку", TODAY)
    assert llm.n == 2 and intent.origin == "Москва"


async def test_understand_gives_up_after_three_bad_answers():
    class Bad(FakeLLM):
        async def complete(self, messages, **kw):
            return LLMResponse(content="нет json")

    with pytest.raises(LLMError):
        await understand(Bad(), "хочу", TODAY)


async def test_understand_passes_previous_intent_and_today():
    llm = FakeLLM()
    prev = UserIntent(origin="Москва", budget_rub=1000)
    await understand(llm, "на три дня", TODAY, previous=prev)
    system = llm.calls[0][1][0]["content"]
    assert "2026-12-16" in system and "Москва" in system


async def test_understand_rejects_empty_and_huge_queries():
    with pytest.raises(ValueError):
        await understand(FakeLLM(), "   ", TODAY)
    with pytest.raises(ValueError):
        await understand(FakeLLM(), "x" * 5000, TODAY)
