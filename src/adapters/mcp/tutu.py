import logging
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import ValidationError

from travel_decision.service.models import HotelOffer, TransportOffer, TravelRequest

from .base import Leg, TransportType, TravelProvider
from .client import McpClient
from .errors import McpArgumentsError, McpResponseError
from dataclasses import dataclass

log = logging.getLogger(__name__)

TUTU_URL = "https://mcp.tutu.ru/mcp"
FALLBACK_SOURCE_URL = "https://www.tutu.ru/"

TRANSPORT_TOOLS = {
    TransportType.AVIA: "search_avia",
    TransportType.BUS: "search_bus",
    TransportType.ETRAIN: "search_etrain",
    TransportType.RAIL: "search_rail",
    TransportType.ANY: "search_multitransport",
}
HOTEL_TOOL = "search_hotels"

# TODO: сопоставление "поле нашей модели -> путь в ответе Tutu" (вложенность через точку).
# Это единственное место, которое нужно поправить после просмотра реальных ответов.
TRANSPORT_FIELDS = {
    "offer_id": "offer_id",
    "transport_type": "transport",
    "origin": "origin",
    "destination": "destination",
    "departure_at": "departure",
    "arrival_at": "arrival",
    "duration_minutes": "duration_min",
    "currency": "price.currency",
    "source_url": "search_results_url",
}
HOTEL_FIELDS = {
    "offer_id": "id",
    "hotel_name": "name",
    "total_price": "price.amount",
    "currency": "price.currency",
    "source_url": "url",
}
# TODO: ключ, под которым лежит список вариантов в ответе
OFFERS_KEY = "variants"

@dataclass(frozen=True)
class TransportToolSpec:
    name: str
    party_arg: str | None
    price_field: str = "price_party.amount"
    from_arg: str = "origin"
    to_arg: str = "destination"
    date_arg: str = "departure_date"


TRANSPORT_TOOLS = {
    TransportType.ANY:    TransportToolSpec("search_multitransport", "adults"),
    TransportType.AVIA:   TransportToolSpec("search_avia", "adults", "price.amount"),
    TransportType.BUS:    TransportToolSpec("search_bus", "adults", "price.amount"),
    TransportType.RAIL:   TransportToolSpec("search_rail", "passengers"),
    TransportType.ETRAIN: TransportToolSpec("search_etrain", None, "price.amount"),
}


def _build_args(
    spec: TransportToolSpec,
    origin: str,
    destination: str,
    on_date: date,
    travelers: int
) -> dict:
    args = {
        spec.from_arg: origin,
        spec.to_arg: destination,
        spec.date_arg: on_date.isoformat(),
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


def _extract_items(payload: Any) -> list[dict]:
    items = payload if isinstance(payload, list) else _get(payload, OFFERS_KEY)
    if not isinstance(items, list):
        raise McpResponseError(f"Не нашёл список вариантов по ключу {OFFERS_KEY!r}")
    return items


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError(f"Некорректная цена: {value!r}") from e


class TutuProvider(TravelProvider):
    name = "tutu"

    def __init__(self, client: McpClient | None = None):
        self.client = client or McpClient(TUTU_URL)

    async def search_transport(
        self,
        request: TravelRequest,
        leg: Leg,
        transport_type: TransportType = TransportType.ANY,
    ) -> list[TransportOffer]:
        if not request.origin:
                    raise McpArgumentsError("Для поиска транспорта нужно место отправки (origin)")
        if not request.destination:
            raise McpArgumentsError("Для поиска транспорта нужно направление (destination)")
        
        forth_date, back_date = self._dates(request)
        if leg is Leg.FORTH:
            origin, destination, on_date = request.origin, request.destination, forth_date
        else:
            origin, destination, on_date = request.destination, request.origin, back_date

        spec = TRANSPORT_TOOLS[transport_type]
        args = _build_args(spec, origin, destination, on_date, request.travelers)
    
        payload = await self.client.call_tool(spec, args)
        retrieved_at = datetime.now(timezone.utc)

        offers = []
        for raw in _extract_items(payload):
            try:
                offers.append(self._parse_transport(raw, request, spec, retrieved_at, transport_type))
            except (ValidationError, ValueError, KeyError) as e:
                log.warning("Пропускаю оффер %s: %s", raw.get("id"), e)
        return offers

    def _parse_transport(
        self,
        raw: dict,
        request: TravelRequest,
        tool: str,
        retrieved_at: datetime,
        transport_type: TransportType
    ) -> TransportOffer:
        offer_content = {field: _get(raw, path) for field, path in TRANSPORT_FIELDS.items()}
        
        departure = datetime.fromisoformat(offer_content["departure_at"])
        arrival = datetime.fromisoformat(offer_content["arrival_at"])
        duration = offer_content["duration_minutes"]
        price = _to_decimal(_get(raw, tool.price_field))
        
        if duration is None:
            duration = int((arrival - departure).total_seconds() // 60)
        return TransportOffer(
            provider=self.name,
            offer_id=str(offer_content["offer_id"]),
            transport_type=offer_content["transport_type"] or (
                transport_type.value if transport_type is not TransportType.ANY else "unknown"
            ),
            origin=offer_content["origin"],
            destination=offer_content["destination"],
            departure_at=departure,
            arrival_at=arrival,
            duration_minutes=int(duration),
            travelers=request.travelers,
            total_price=price,
            currency=offer_content["currency"] or "RUB",
            retrieved_at=retrieved_at,
            source_url=offer_content["source_url"] or FALLBACK_SOURCE_URL,
        )

    async def search_hotels(self, request: TravelRequest) -> list[HotelOffer]:
        if not request.destination:
            raise McpArgumentsError("Для поиска отеля нужно направление (destination)")
        check_in, check_out = self._dates(request)
        # TODO: сверить имена аргументов со схемой инструмента
        args = {
            "city": request.destination,
            "check_in": check_in.isoformat(),
            "check_out": check_out.isoformat(),
            "guests": request.travelers,
        }
        payload = await self.client.call_tool(HOTEL_TOOL, args)
        retrieved_at = datetime.now(timezone.utc)

        offers = []
        for raw in _extract_items(payload):
            try:
                offer_content = {field: _get(raw, path) for field, path in HOTEL_FIELDS.items()}
                offers.append(HotelOffer(
                    provider=self.name,
                    offer_id=str(offer_content["offer_id"]),
                    hotel_name=offer_content["hotel_name"],
                    check_in=check_in,
                    check_out=check_out,
                    guest_count=request.travelers,
                    nights=(check_out - check_in).days,
                    total_price=_to_decimal(offer_content["total_price"]),
                    currency=offer_content["currency"] or "RUB",
                    retrieved_at=retrieved_at,
                    source_url=offer_content["source_url"] or FALLBACK_SOURCE_URL,
                ))
            except (ValidationError, ValueError, KeyError) as e:
                log.warning("Пропускаю отель %s: %s", raw.get("id"), e)
        return offers

    @staticmethod
    def _dates(request: TravelRequest) -> tuple[date, date]:
        if request.departure_date is None:
            raise McpArgumentsError("Нужен departure_date")
        back = request.return_date or request.departure_date + timedelta(days=request.duration_days)
        if back <= request.departure_date:
            raise McpArgumentsError("return_date должна быть позже departure_date")
        return request.departure_date, back