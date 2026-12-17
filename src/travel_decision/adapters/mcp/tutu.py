import logging
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import ValidationError

from travel_decision.service.models import (
    HotelOffer,
    TransportOffer,
    TransportSegment,
    TravelRequest,
)

from .base import Leg, TransportType, TravelProvider
from .client import McpClient
from .errors import McpArgumentsError, McpResponseError, McpToolError

log = logging.getLogger(__name__)

TUTU_URL = "https://mcp.tutu.ru/mcp"
FALLBACK_SOURCE_URL = "https://www.tutu.ru/"

PAGE_SIZE = 10
NO_COVERAGE = re.compile(r"has no [a-z_]+_id in Tutu's index")


@dataclass(frozen=True)
class TransportToolSpec:
    name: str
    mode: str | None
    party_arg: str | None
    items_key: str = "offers"
    from_arg: str = "origin"
    to_arg: str = "destination"
    date_arg: str = "departure_date"


TRANSPORT_TOOLS = {
    TransportType.ANY: TransportToolSpec("search_multitransport", None, "adults"),
    TransportType.AVIA: TransportToolSpec("search_avia", "avia", "adults"),
    TransportType.BUS: TransportToolSpec("search_bus", "bus", "adults"),
    TransportType.RAIL: TransportToolSpec("search_rail", "rail", "passengers"),
    TransportType.ETRAIN: TransportToolSpec("search_etrain", "etrain", None),
}
HOTEL_TOOL = "search_hotels"


def _build_args(
    spec: TransportToolSpec, origin: str, destination: str, on_date: date, travelers: int
) -> dict:
    args = {
        spec.from_arg: origin.strip(),
        spec.to_arg: destination.strip(),
        spec.date_arg: on_date.isoformat(),
        "page_size": PAGE_SIZE,
    }
    if spec.party_arg:
        args[spec.party_arg] = travelers
    return args


def _get(raw: dict, path: str, default: Any = None) -> Any:
    cur: Any = raw

    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default

        cur = cur[part]
    return cur


def _money(obj: Any) -> tuple[Decimal, str]:
    if not isinstance(obj, dict):
        raise ValueError(f"Нет цены: {obj!r}")
    try:
        amount = Decimal(str(obj["amount"]))
    except (InvalidOperation, KeyError) as e:
        raise ValueError(f"Некорректная цена: {obj!r}") from e
    currency = obj.get("currency")
    if not isinstance(currency, str):
        raise ValueError("В цене нет валюты")
    return amount, currency


def _geo_id(value: Any) -> str | None:
    return None if value is None else str(value)


def _items(payload: Any, key: str) -> list[dict]:
    items = _get(payload, key) if isinstance(payload, dict) else None

    if not isinstance(items, list) or any(not isinstance(i, dict) for i in items):
        raise McpResponseError(f"Не нашёл список вариантов по ключу {key!r}")

    return items


def _check_resolved(payload: dict, pairs: list[tuple[str, str, str]]) -> None:
    """pairs: (путь в meta, что просили, как называется)."""
    for path, expected, label in pairs:
        resolved = _get(payload, path)
        if not isinstance(resolved, str):
            raise McpResponseError(f"Tutu не подтвердил {label} «{expected}»")
        if resolved.strip().casefold() != expected.strip().casefold():
            raise McpResponseError(f"Tutu подставил «{resolved}» вместо {label} «{expected}»")


class TutuProvider(TravelProvider):
    name = "tutu"

    def __init__(self, client: McpClient | None = None):
        self.client = client or McpClient(TUTU_URL)

    async def __aenter__(self) -> "TutuProvider":
        await self.client.__aenter__()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.client.__aexit__(*exc_info)

    async def search_transport(
        self,
        request: TravelRequest,
        leg: Leg,
        transport_type: TransportType = TransportType.ANY,
    ) -> list[TransportOffer]:
        if not request.origin:
            raise McpArgumentsError("Для поиска транспорта нужно место отправления (origin)")
        if not request.destination:
            raise McpArgumentsError("Для поиска транспорта нужно направление (destination)")

        forth_date, back_date = self._dates(request)
        if leg is Leg.FORTH:
            origin, destination, on_date = request.origin, request.destination, forth_date
        else:
            origin, destination, on_date = request.destination, request.origin, back_date

        spec = TRANSPORT_TOOLS[transport_type]
        args = _build_args(spec, origin, destination, on_date, request.travelers)
        try:
            payload = await self.client.call_tool(spec.name, args)
        except McpToolError as e:
            if NO_COVERAGE.search(str(e)):
                log.info("%s: нет покрытия %s -> %s", spec.name, origin, destination)
                return []
            raise
        retrieved_at = datetime.now(UTC)

        items = _items(payload, spec.items_key)
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        if spec.mode:
            _check_resolved(
                payload,
                [
                    ("meta.from.name", origin, "город отправления"),
                    ("meta.to.name", destination, "город назначения"),
                ],
            )

        offers = []
        for raw in items:
            try:
                if spec.mode:
                    offers.append(self._parse_concrete(raw, meta, spec, request, retrieved_at))
                else:
                    offers.append(
                        self._parse_multitransport(raw, origin, destination, request, retrieved_at)
                    )
            except (ValidationError, ValueError, KeyError, TypeError) as e:
                log.warning("Пропускаю оффер %s: %s", raw.get("offer_id"), e)
        return offers

    def _parse_concrete(
        self,
        raw: dict,
        meta: dict,
        spec: TransportToolSpec,
        request: TravelRequest,
        retrieved_at: datetime,
    ) -> TransportOffer:
        leg = raw["legs"][0]

        segments = [
            TransportSegment(
                origin=seg["from"],
                destination=seg["to"],
                departure_at=datetime.fromisoformat(seg["departure_at"]),
                arrival_at=datetime.fromisoformat(seg["arrival_at"]),
                carrier=seg.get("carrier"),
                voyage_no=seg.get("voyage_no"),
                origin_geo_id=_geo_id(seg.get("from_geo_point_id")),
                destination_geo_id=_geo_id(seg.get("to_geo_point_id")),
            )
            for seg in leg["segments"]
        ]

        departure = datetime.fromisoformat(leg["departure_at"])
        arrival = datetime.fromisoformat(leg["arrival_at"])
        duration = raw.get("duration_min") or leg.get("duration_min")

        if duration is None:
            duration = int((arrival - departure).total_seconds() // 60)

        pricing = meta.get("pricing")
        basis = pricing.get("basis") if isinstance(pricing, dict) else None
        expected = "party_total" if spec.mode in ("avia", "bus") else "per_seat"

        if raw.get("price") is None or basis != expected:
            raise ValueError(f"Цена не подтверждена (basis={basis!r})")

        amount, currency = _money(raw["price"])
        if basis == "party_total":
            total, estimate = amount, False
        else:
            party = raw.get("price_party")
            if party is not None and _money(party)[1] == currency:
                total = _money(party)[0]
            else:
                total = amount * request.travelers
            estimate = True

        source_url = raw.get("search_results_url")
        if spec.mode == "etrain":
            source_url = raw.get("checkout_url") or source_url

        link_kind = None
        if source_url:
            link_kind = "timetable" if spec.mode == "etrain" else "search_results"

        origin_meta, dest_meta = meta.get("from") or {}, meta.get("to") or {}
        return TransportOffer(
            provider=self.name,
            offer_id=str(raw["offer_id"]),
            transport_type=spec.mode,
            origin=origin_meta.get("name") or request.origin,
            destination=dest_meta.get("name") or request.destination,
            departure_at=departure,
            arrival_at=arrival,
            duration_minutes=int(duration),
            travelers=request.travelers,
            total_price=total,
            currency=currency,
            retrieved_at=retrieved_at,
            source_url=source_url or FALLBACK_SOURCE_URL,
            link_kind=link_kind,
            origin_geo_id=_geo_id(origin_meta.get("geo_id")),
            destination_geo_id=_geo_id(dest_meta.get("geo_id")),
            segments=segments,
            price_basis=basis,
            price_is_estimate=estimate,
        )

    def _parse_multitransport(
        self,
        raw: dict,
        origin: str,
        destination: str,
        request: TravelRequest,
        retrieved_at: datetime,
    ) -> TransportOffer:
        # TODO: формат variants взят из прежнего tutu.py, на реальном ответе не проверен.
        departure = datetime.fromisoformat(raw["departure"])
        arrival = datetime.fromisoformat(raw["arrival"])
        duration = raw.get("duration_min")
        if duration is None:
            duration = int((arrival - departure).total_seconds() // 60)
        amount, currency = _money(raw["price_party"])  # цена за всю группу
        mode = raw.get("transport") or "unknown"
        source_url = raw.get("search_results_url")
        return TransportOffer(
            provider=self.name,
            offer_id=str(raw["offer_id"]),
            transport_type=mode,
            origin=raw.get("origin") or origin,
            destination=raw.get("destination") or destination,
            departure_at=departure,
            arrival_at=arrival,
            duration_minutes=int(duration),
            travelers=request.travelers,
            total_price=amount,
            currency=currency,
            retrieved_at=retrieved_at,
            source_url=source_url or FALLBACK_SOURCE_URL,
            link_kind="search_results" if source_url else None,
            price_basis="party_total",
            price_is_estimate=mode in ("rail", "etrain"),
        )

    async def search_hotels(self, request: TravelRequest) -> list[HotelOffer]:
        if not request.destination:
            raise McpArgumentsError("Для поиска отеля нужно направление (destination)")

        check_in, check_out = self._dates(request)
        args = {
            "city_name": request.destination.strip(),
            "check_in": check_in.isoformat(),
            "check_out": check_out.isoformat(),
            "adults": request.travelers,
            "page_size": PAGE_SIZE,
        }

        payload = await self.client.call_tool(HOTEL_TOOL, args)
        retrieved_at = datetime.now(UTC)

        hotels = _items(payload, "hotels")
        nights = (check_out - check_in).days
        stay = payload.get("stay")
        if not isinstance(stay, dict) or any(
            stay.get(k) != v
            for k, v in {
                "check_in": args["check_in"],
                "check_out": args["check_out"],
                "nights": nights,
            }.items()
        ):
            raise McpResponseError("Даты проживания в ответе не совпадают с запросом")
        _check_resolved(
            payload, [("meta.resolved_geo.name", request.destination, "город проживания")]
        )

        offers = []
        for raw in hotels:
            try:
                offers.append(self._parse_hotel(raw, args, nights, request, retrieved_at))
            except (ValidationError, ValueError, KeyError, TypeError) as e:
                log.warning("Пропускаю отель %s: %s", raw.get("hotel_id"), e)
        return offers

    def _parse_hotel(
        self,
        raw: dict,
        args: dict,
        nights: int,
        request: TravelRequest,
        retrieved_at: datetime,
    ) -> HotelOffer:
        rate = raw.get("best_offer") or {}
        if not isinstance(rate, dict):
            raise ValueError("Некорректный тариф отеля")

        ref = raw.get("checkout_ref")
        if isinstance(ref, dict):
            for field in ("check_in", "check_out", "adults"):
                if ref.get(field) is not None and ref[field] != args[field]:
                    raise ValueError(f"checkout_ref.{field} не совпадает с запросом")

        if rate.get("price_basis") != "stay_total" or rate.get("price") is None:
            raise ValueError(f"Цена не за весь период (basis={rate.get('price_basis')!r})")

        amount, currency = _money(rate["price"])
        source_url = rate.get("checkout_url") or raw.get("checkout_url")

        return HotelOffer(
            provider=self.name,
            offer_id=str(raw.get("tutu_offer_id") or rate["offerpack_hash"]),
            hotel_id=str(raw["hotel_id"]),
            hotel_name=raw["name"],
            check_in=date.fromisoformat(args["check_in"]),
            check_out=date.fromisoformat(args["check_out"]),
            guest_count=request.travelers,
            nights=nights,
            total_price=amount,
            currency=currency,
            retrieved_at=retrieved_at,
            source_url=source_url or FALLBACK_SOURCE_URL,
        )

    @staticmethod
    def _dates(request: TravelRequest) -> tuple[date, date]:
        if request.departure_date is None:
            raise McpArgumentsError("Нужна departure_date")
        back = request.return_date or request.departure_date + timedelta(days=request.duration_days)
        if back <= request.departure_date:
            raise McpArgumentsError("return_date должна быть позже departure_date")
        return request.departure_date, back
