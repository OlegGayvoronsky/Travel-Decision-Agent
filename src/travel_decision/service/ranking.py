"""Шаг 9 дизайна: простая формула ранжирования. Обязательные ограничения проверены раньше."""

from travel_decision.service.models import SearchCriteria, Trip, TripStatus

WEIGHTS = {"price": 0.45, "time": 0.30, "schedule": 0.25}
# Предпочтения пользователя пока не участвуют: для них нужны данные о направлениях (RAG, этап 3).
DEFAULT_TIME_REFERENCE = 600  # минут в одну сторону, если лимит не задан
TRANSFER_PENALTY = 0.8


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def _comfort(hour: int) -> float:
    return 1.0 if 7 <= hour <= 22 else 0.4  # ночное отправление или прибытие неудобно


def score_trip(trip: Trip, criteria: SearchCriteria) -> tuple[float, dict[str, float]]:
    if trip.currency == "RUB" and criteria.budget_rub > 0:
        price = _clamp(1 - float(trip.total_price / criteria.budget_rub))
    else:
        price = 0.0

    per_leg = criteria.max_travel_minutes or DEFAULT_TIME_REFERENCE
    time_score = _clamp(1 - trip.total_travel_minutes / (2 * per_leg))

    hours = [
        trip.forth.departure_at.hour,
        trip.forth.arrival_at.hour,
        trip.back.departure_at.hour,
        trip.back.arrival_at.hour,
    ]
    schedule = sum(_comfort(h) for h in hours) / len(hours)
    transfers = max(len(trip.forth.segments) - 1, 0) + max(len(trip.back.segments) - 1, 0)
    schedule *= TRANSFER_PENALTY**transfers

    parts = {"price": round(price, 3), "time": round(time_score, 3), "schedule": round(schedule, 3)}
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return round(total, 4), parts


def rank_trips(trips: list[Trip], criteria: SearchCriteria) -> list[Trip]:
    """Проставить оценку и отсортировать: сначала valid, внутри группы по убыванию оценки."""
    ranked = []
    for t in trips:
        if t.status is TripStatus.NOT_FEASIBLE:
            continue
        score, parts = score_trip(t, criteria)
        ranked.append(t.model_copy(update={"score": score, "score_parts": parts}))
    order = {TripStatus.VALID: 0, TripStatus.PARTIAL: 1}
    return sorted(ranked, key=lambda t: (order[t.status], -(t.score or 0), t.total_price))


def select_top(ranked: list[Trip], limit: int) -> list[Trip]:
    """Сначала лучшая поездка каждого направления, потом добираем остальными."""
    chosen: list[Trip] = []
    seen: set[str] = set()
    for t in ranked:
        key = t.destination.casefold()
        if key not in seen:
            seen.add(key)
            chosen.append(t)
        if len(chosen) == limit:
            return chosen
    for t in ranked:
        if t not in chosen:
            chosen.append(t)
        if len(chosen) == limit:
            break
    return chosen
