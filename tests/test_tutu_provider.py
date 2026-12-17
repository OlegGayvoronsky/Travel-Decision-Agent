"""Разбор ответов Tutu: формы ответов взяты из референсного проекта."""

from decimal import Decimal

import pytest

from travel_decision.adapters.mcp.base import Leg, TransportType
from travel_decision.adapters.mcp.errors import McpResponseError, McpToolError
from travel_decision.adapters.mcp.tutu import TutuProvider


class FakeClient:
    def __init__(self, payload=None, error: Exception | None = None):
        self.payload, self.error, self.calls = payload, error, []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.error:
            raise self.error
        return self.payload


def leg(origin, destination, departure, arrival, label="outbound", segments=None):
    seg = {
        "from": origin,
        "to": destination,
        "departure_at": departure,
        "arrival_at": arrival,
        "voyage_no": "T-1",
        "carrier": "Тест",
        "from_geo_point_id": 1,
        "to_geo_point_id": 2,
    }
    return {**seg, "label": label, "segments": segments or [seg]}


def transport_payload(origin, destination, offers, basis="party_total"):
    return {
        "offers": offers,
        "meta": {
            "from": {"name": origin, "geo_id": 39},
            "to": {"name": destination, "geo_id": 431},
            "pricing": {"basis": basis},
            "has_more": False,
        },
    }


async def test_avia_forth_uses_party_price_and_keeps_link_data(req):
    payload = transport_payload(
        "Москва",
        "Казань",
        [
            {
                "offer_id": "a1",
                "legs": [
                    leg(
                        "Шереметьево",
                        "Казань",
                        "2026-12-18T08:00:00+03:00",
                        "2026-12-18T09:30:00+03:00",
                    )
                ],
                "price": {"amount": "9000.50", "currency": "RUB"},
                "search_results_url": "https://avia.tutu.ru/offers/?route[0]=39-18122026-431&pin=abc",
            }
        ],
        "party_total",
    )
    client = FakeClient(payload)
    offers = await TutuProvider(client).search_transport(req, Leg.FORTH, TransportType.AVIA)

    name, args = client.calls[0]
    assert name == "search_avia"
    assert args["origin"] == "Москва" and args["departure_date"] == "2026-12-18"
    assert args["adults"] == 2
    o = offers[0]
    assert o.total_price == Decimal("9000.50") and not o.price_is_estimate
    assert o.duration_minutes == 90
    assert (
        str(o.source_url).startswith("https://avia.tutu.ru/offers/")
        and o.link_kind == "search_results"
    )
    assert (o.origin_geo_id, o.destination_geo_id) == ("39", "431")
    assert o.segments[0].origin_geo_id == "1"


async def test_back_leg_swaps_route_and_uses_return_date(req):
    payload = transport_payload("Казань", "Москва", [])
    client = FakeClient(payload)
    await TutuProvider(client).search_transport(req, Leg.BACK, TransportType.BUS)
    name, args = client.calls[0]
    assert name == "search_bus"
    assert args["origin"] == "Казань" and args["destination"] == "Москва"
    assert args["departure_date"] == "2026-12-21"


async def test_rail_price_is_per_seat_and_marked_estimate(req):
    payload = transport_payload(
        "Москва",
        "Казань",
        [
            {
                "offer_id": "r1",
                "legs": [
                    leg(
                        "Казанский вокзал",
                        "Казань",
                        "2026-12-18T20:00:00+03:00",
                        "2026-12-19T06:00:00+03:00",
                    )
                ],
                "price": {"amount": "2000", "currency": "RUB"},
                "price_party": {"amount": "4000", "currency": "RUB"},
                "search_results_url": "https://www.tutu.ru/poezda/x",
            }
        ],
        "per_seat",
    )
    client = FakeClient(payload)
    [o] = await TutuProvider(client).search_transport(req, Leg.FORTH, TransportType.RAIL)
    assert client.calls[0][1]["passengers"] == 2
    assert o.total_price == Decimal("4000") and o.price_is_estimate and o.price_basis == "per_seat"


async def test_etrain_has_no_party_arg_and_multiplies_seat_price(req):
    payload = transport_payload(
        "Москва",
        "Казань",
        [
            {
                "offer_id": "e1",
                "legs": [
                    leg(
                        "Москва", "Казань", "2026-12-18T10:00:00+03:00", "2026-12-18T12:00:00+03:00"
                    )
                ],
                "price": {"amount": "300", "currency": "RUB"},
                "checkout_url": "https://www.tutu.ru/rasp/x",
            }
        ],
        "per_seat",
    )
    client = FakeClient(payload)
    [o] = await TutuProvider(client).search_transport(req, Leg.FORTH, TransportType.ETRAIN)
    assert not ({"adults", "passengers"} & set(client.calls[0][1]))
    assert o.total_price == Decimal("600") and o.link_kind == "timetable"


async def test_offer_with_unexpected_price_basis_is_skipped(req):
    payload = transport_payload(
        "Москва",
        "Казань",
        [
            {
                "offer_id": "x",
                "legs": [leg("A", "B", "2026-12-18T10:00:00+03:00", "2026-12-18T12:00:00+03:00")],
                "price": {"amount": "100", "currency": "RUB"},
            }
        ],
        "unknown",
    )
    assert (
        await TutuProvider(FakeClient(payload)).search_transport(req, Leg.FORTH, TransportType.AVIA)
        == []
    )


async def test_substituted_city_raises(req):
    payload = transport_payload("Москва", "Тула", [])
    with pytest.raises(McpResponseError):
        await TutuProvider(FakeClient(payload)).search_transport(req, Leg.FORTH, TransportType.AVIA)


async def test_no_coverage_returns_empty_list(req):
    err = McpToolError("search_rail: city has no station_id in Tutu's index")
    assert (
        await TutuProvider(FakeClient(error=err)).search_transport(
            req, Leg.FORTH, TransportType.RAIL
        )
        == []
    )


def hotel_payload(city="Казань", nights=3, rate_overrides=None, checkout_ref=None):
    rate = {
        "price": {"amount": "12000", "currency": "RUB"},
        "price_basis": "stay_total",
        "checkout_url": "https://hotel.tutu.ru/h1",
        "offerpack_hash": "hash1",
        **(rate_overrides or {}),
    }
    hotel = {"hotel_id": "h1", "tutu_offer_id": "o1", "name": "Отель", "best_offer": rate}
    if checkout_ref:
        hotel["checkout_ref"] = checkout_ref
    return {
        "hotels": [hotel],
        "meta": {"resolved_geo": {"name": city}},
        "stay": {"check_in": "2026-12-18", "check_out": "2026-12-21", "nights": nights},
    }


async def test_hotel_parsed(req):
    client = FakeClient(hotel_payload())
    [h] = await TutuProvider(client).search_hotels(req)
    name, args = client.calls[0]
    assert name == "search_hotels" and args["city_name"] == "Казань" and args["adults"] == 2
    assert h.total_price == Decimal("12000") and h.nights == 3 and h.hotel_id == "h1"
    assert str(h.source_url) == "https://hotel.tutu.ru/h1"


async def test_hotel_price_not_for_whole_stay_is_skipped(req):
    payload = hotel_payload(rate_overrides={"price_basis": "per_night"})
    assert await TutuProvider(FakeClient(payload)).search_hotels(req) == []


async def test_hotel_wrong_dates_raise(req):
    with pytest.raises(McpResponseError):
        await TutuProvider(FakeClient(hotel_payload(nights=2))).search_hotels(req)


async def test_hotel_guest_mismatch_is_skipped(req):
    payload = hotel_payload(checkout_ref={"adults": 1})
    assert await TutuProvider(FakeClient(payload)).search_hotels(req) == []
