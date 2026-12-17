"""Шаги 7-8 дизайна: сборка поездок и проверка ограничений. Чистый Python, без LLM."""

import hashlib
import itertools
from datetime import datetime, timedelta
from decimal import Decimal

from travel_decision.adapters.mcp.base import Leg
from travel_decision.service.models import (
    HotelOffer,
    TransportOffer,
    TravelRequest,
    Trip,
    TripIssue,
    TripStatus,
)

STALE_AFTER = timedelta(minutes=30)
TOP_K = 5  # сколько самых дешёвых предложений каждого вида комбинируем
PARTIAL_CODES = {"currency"}  # предупреждения, из-за которых поездка считается неполной


def make_trip_id(
    destination: str, forth: TransportOffer, back: TransportOffer, hotel: HotelOffer
) -> str:
    raw = f"{destination.casefold()}|{forth.offer_id}|{back.offer_id}|{hotel.offer_id}"
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def filter_transport(
    offers: list[TransportOffer], request: TravelRequest, leg: Leg
) -> tuple[list[TransportOffer], list[dict]]:
    """Отсеять предложения, которые заведомо не подходят. Причины возвращаем для трассировки."""
    expected = request.departure_date if leg is Leg.FORTH else request.return_date
    kept, excluded = [], []
    for o in offers:
        if o.departure_at.date() != expected:
            reason = "date_mismatch"
        elif o.travelers != request.travelers:
            reason = "travelers_mismatch"
        elif (
            request.max_travel_minutes is not None
            and o.duration_minutes > request.max_travel_minutes
        ):
            reason = "too_long"
        else:
            kept.append(o)
            continue
        excluded.append({"offer_id": o.offer_id, "leg": leg.value, "reason": reason})
    return kept, excluded


def check_trip(
    request: TravelRequest,
    forth: TransportOffer,
    back: TransportOffer,
    hotel: HotelOffer,
    now: datetime,
) -> tuple[Decimal, str, list[TripIssue]]:
    """Вернуть (общая стоимость, валюта, найденные проблемы)."""
    issues: list[TripIssue] = []

    def add(code: str, message: str, severity: str = "error") -> None:
        issues.append(TripIssue(code=code, message=message, severity=severity))

    if forth.departure_at.date() != request.departure_date:
        add("date_mismatch", "Дата отправления туда не совпадает с запросом.")
    if back.departure_at.date() != request.return_date:
        add("date_mismatch", "Дата отправления обратно не совпадает с запросом.")
    if forth.arrival_at >= back.departure_at:
        add("timeline", "Обратный транспорт отправляется раньше прибытия.")

    for label, offer in (("туда", forth), ("обратно", back)):
        if offer.travelers != request.travelers:
            add(
                "travelers_mismatch",
                f"Транспорт {label} найден для другого числа путешественников.",
            )
        limit = request.max_travel_minutes
        if limit is not None and offer.duration_minutes > limit:
            add("too_long", f"Дорога {label} {offer.duration_minutes} мин, лимит {limit} мин.")

    nights = (request.return_date - request.departure_date).days
    if hotel.check_in != request.departure_date or hotel.check_out != request.return_date:
        add("hotel_dates", "Даты проживания не совпадают с датами поездки.")
    if hotel.nights != nights:
        add("hotel_nights", f"Число ночей в отеле {hotel.nights}, нужно {nights}.")
    if hotel.guest_count != request.travelers:
        add("hotel_guests", "Отель найден для другого числа гостей.")

    arrival_day = forth.arrival_at.date()
    if arrival_day >= hotel.check_out:
        add("late_arrival", "Прибытие после даты выезда из отеля.")
    elif arrival_day > hotel.check_in:
        add(
            "late_arrival",
            "Прибытие позже даты заезда: первая ночь в отеле не используется.",
            "warning",
        )
    departure_back_day = back.departure_at.date()
    if departure_back_day > hotel.check_out:
        add(
            "extra_night",
            "Обратный транспорт позже выезда из отеля: нужна ещё одна ночь.",
            "warning",
        )
    elif departure_back_day < hotel.check_out:
        add("early_departure", "Обратный транспорт раньше выезда из отеля.", "warning")

    currencies = {forth.currency, back.currency, hotel.currency}
    total = forth.total_price + back.total_price + hotel.total_price
    if currencies != {"RUB"}:
        add(
            "currency",
            f"Валюты {sorted(currencies)}: сравнить с бюджетом в рублях нельзя.",
            "warning",
        )
        currency = "MIXED" if len(currencies) > 1 else next(iter(currencies))
    else:
        currency = "RUB"
        if total > request.budget_rub:
            add("over_budget", f"Стоимость {total} ₽ выше бюджета {request.budget_rub} ₽.")

    if forth.price_is_estimate or back.price_is_estimate:
        add(
            "price_estimate",
            "Цена одного из билетов рассчитана как цена места × число пассажиров.",
            "warning",
        )
    oldest = min(forth.retrieved_at, back.retrieved_at, hotel.retrieved_at)
    if now - oldest > STALE_AFTER:
        add("stale", "Данные получены больше 30 минут назад, цены могли измениться.", "warning")
    return total, currency, issues


def status_of(issues: list[TripIssue]) -> TripStatus:
    if any(i.severity == "error" for i in issues):
        return TripStatus.NOT_FEASIBLE
    if any(i.code in PARTIAL_CODES for i in issues):
        return TripStatus.PARTIAL
    return TripStatus.VALID


def build_trips(
    request: TravelRequest,
    forth_offers: list[TransportOffer],
    back_offers: list[TransportOffer],
    hotels: list[HotelOffer],
    now: datetime,
    top_k: int = TOP_K,
) -> tuple[list[Trip], list[dict]]:
    """Собрать поездки из самых дешёвых предложений. Вернуть (поездки, исключённые)."""
    forth, ex_forth = filter_transport(forth_offers, request, Leg.FORTH)
    back, ex_back = filter_transport(back_offers, request, Leg.BACK)
    forth = sorted(forth, key=lambda o: (o.total_price, o.duration_minutes))[:top_k]
    back = sorted(back, key=lambda o: (o.total_price, o.duration_minutes))[:top_k]
    hotels = sorted(hotels, key=lambda h: h.total_price)[:top_k]

    trips = []
    for f, b, h in itertools.product(forth, back, hotels):
        total, currency, issues = check_trip(request, f, b, h, now)
        trips.append(
            Trip(
                trip_id=make_trip_id(request.destination, f, b, h),
                destination=request.destination,
                forth=f,
                back=b,
                hotel=h,
                total_price=total,
                currency=currency,
                total_travel_minutes=f.duration_minutes + b.duration_minutes,
                status=status_of(issues),
                issues=issues,
            )
        )
    return trips, ex_forth + ex_back
