from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, model_validator

TransportKind = Literal["avia", "rail", "bus", "etrain"]


class Request(BaseModel):
    request_id: str
    text: str


# ----------------------------------------------------------------------------- запрос


class UserIntent(BaseModel):
    """Что LLM извлекла из текста пользователя. Может быть неполным, перед поиском проверяется."""

    origin: str | None = None
    destination: str | None = None
    travelers: int | None = Field(default=None, ge=1, le=6)
    duration_days: int | None = Field(default=None, ge=1, le=30)
    budget_rub: Decimal | None = Field(default=None, ge=0)
    max_travel_minutes: int | None = Field(default=None, ge=0)
    preferences: list[str] = []
    transport_types: list[TransportKind] = []  # пусто: без предпочтений, ищем среди всех
    departure_date: date | None = None
    return_date: date | None = None
    # Относительные даты, которые считает Python, а не LLM
    relative_dates: Literal["nearest_weekend"] | None = None


class SearchCriteria(BaseModel):
    """Проверенные условия поиска без конкретного направления."""

    origin: str = Field(min_length=1)
    travelers: int = Field(ge=1)
    duration_days: int = Field(ge=1)
    budget_rub: Decimal = Field(ge=0)
    max_travel_minutes: int | None = Field(default=None, ge=0)  # None: без ограничения
    preferences: list[str] = []
    departure_date: date
    return_date: date
    transport_types: list[str] = []  # пусто: искать среди всех видов транспорта

    @model_validator(mode="after")
    def check_dates(self):
        if self.return_date <= self.departure_date:
            raise ValueError("Дата возвращения должна быть позже даты отправления.")
        return self

    def for_destination(self, destination: str) -> "TravelRequest":
        return TravelRequest(destination=destination, **self.model_dump())


class TravelRequest(SearchCriteria):
    destination: str = Field(min_length=1)


class DestinationCandidate(BaseModel):
    name: str = Field(min_length=1)
    reason: str | None = None
    # Откуда взято направление. Сейчас "user" и "llm"; "rag" появится на этапе 3.
    source: Literal["user", "llm", "rag"] = "llm"


# ----------------------------------------------------------------------------- предложения


class TransportSegment(BaseModel):
    origin: str
    destination: str
    departure_at: AwareDatetime
    arrival_at: AwareDatetime
    carrier: str | None = None
    voyage_no: str | None = None
    origin_geo_id: str | None = None
    destination_geo_id: str | None = None


class TransportOffer(BaseModel):
    provider: str
    offer_id: str
    transport_type: str
    origin: str
    destination: str
    departure_at: AwareDatetime
    arrival_at: AwareDatetime
    duration_minutes: int = Field(ge=0)
    travelers: int = Field(ge=1)
    total_price: Decimal = Field(ge=0)
    currency: str
    retrieved_at: AwareDatetime
    source_url: HttpUrl
    link_kind: Literal["search_results", "timetable"] | None = None
    origin_geo_id: str | None = None
    destination_geo_id: str | None = None
    segments: list[TransportSegment] = []
    price_basis: Literal["party_total", "per_seat", "unknown"] = "unknown"
    price_is_estimate: bool = False


class HotelOffer(BaseModel):
    provider: str
    offer_id: str
    hotel_name: str
    check_in: date
    check_out: date
    guest_count: int = Field(ge=1)
    nights: int = Field(ge=1)
    total_price: Decimal = Field(ge=0)
    currency: str
    retrieved_at: AwareDatetime
    source_url: HttpUrl
    hotel_id: str | None = None


class TravelDestination(BaseModel):
    """Карточка направления из RAG-базы (этап 3)."""

    destination_id: str
    name: str
    region: str
    country: str
    description: str
    tags: list[str]
    highlights: list[str]
    recommended_days: int = Field(ge=1)
    seasonality: str
    source_url: HttpUrl
    last_reviewed_at: AwareDatetime


class TripCandidates(BaseModel):
    transport_forth: list[TransportOffer]
    transport_back: list[TransportOffer]
    hotel: HotelOffer
    destination: TravelDestination


# ----------------------------------------------------------------------------- поездки


class TripStatus(StrEnum):
    VALID = "valid"  # обязательные условия выполнены, данных достаточно
    PARTIAL = "partial"  # часть сведений неизвестна или несопоставима
    NOT_FEASIBLE = "not_feasible"  # условия нарушены


class TripIssue(BaseModel):
    code: str
    message: str
    severity: Literal["error", "warning"]


class Trip(BaseModel):
    trip_id: str
    destination: str
    forth: TransportOffer
    back: TransportOffer
    hotel: HotelOffer
    total_price: Decimal
    currency: str
    total_travel_minutes: int
    status: TripStatus
    issues: list[TripIssue] = []
    score: float | None = None
    score_parts: dict[str, float] = {}


class RankedTrip(BaseModel):
    trip: Trip
    why: str | None = None
    pros: list[str] = []
    cons: list[str] = []


# ----------------------------------------------------------------------------- запуск


class SearchLimits(BaseModel):
    """Жёсткие ограничения на один запуск, чтобы поиск не продолжался бесконечно."""

    max_destinations: int = Field(default=5, ge=1, le=10)  # сколько направлений можно проверить
    max_mcp_calls: int = Field(default=30, ge=1, le=200)
    max_results: int = Field(default=3, ge=1, le=5)
    react_max_steps: int = Field(default=10, ge=1, le=30)  # ходов LLM в ReAct
    # Виды транспорта, если пользователь не ограничил их в запросе ("any": search_multitransport)
    default_transport_types: list[Literal["any", "avia", "rail", "bus", "etrain"]] = ["any"]


class TraceEvent(BaseModel):
    t_ms: int  # миллисекунды от начала запуска
    kind: Literal["step", "llm", "tool", "mcp", "python", "error"]
    name: str
    data: dict[str, Any] = {}
    duration_ms: int | None = None


class RunMetrics(BaseModel):
    elapsed_s: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    mcp_calls: int = 0
    mcp_errors: int = 0
    destinations_checked: int = 0
    trips_built: int = 0
    trips_valid: int = 0
    steps: int = 0  # ходы ReAct


class PipelineResult(BaseModel):
    request_id: str
    pipeline: str
    query: str
    status: Literal["ok", "needs_clarification", "no_results", "error"]
    clarification: str | None = None
    error: str | None = None
    intent: UserIntent | None = None
    criteria: SearchCriteria | None = None
    destinations_checked: list[str] = []
    trips: list[RankedTrip] = []
    summary: str | None = None
    notes: list[str] = []
    metrics: RunMetrics = RunMetrics()
    trace: list[TraceEvent] = []
