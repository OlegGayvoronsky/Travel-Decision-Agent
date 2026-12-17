"""Шаг 10 дизайна: LLM объясняет проверенные поездки.

Факты (цены, даты) показываются из структур, а не из текста LLM.
"""

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError

from travel_decision.service.llm import LLM, parse_json_object
from travel_decision.service.models import SearchCriteria, Trip

SYSTEM_PROMPT = """Ты помогаешь выбрать поездку. Тебе дают условия пользователя и уже проверенные \
варианты (JSON). Ответ: один JSON-объект:
{"summary": "2-3 предложения: чем варианты отличаются", \
"trips": [{"trip_id": "...", "why": "почему подходит под пожелания", \
"pros": ["..."], "cons": ["..."]}]}

Правила:
- пиши по-русски, коротко: why одно предложение, pros и cons по 1-3 пункта;
- не называй и не пересчитывай цены, даты и время: они показываются отдельно из данных;
- опирайся на переданные факты (стоимость, дорога, пересадки, предупреждения, оценки);
- о самом городе говори только общеизвестное и осторожно, без выдуманных деталей;
- trip_id бери только из переданных вариантов."""


class _Item(BaseModel):
    trip_id: str
    why: str | None = None
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)


class _Explanation(BaseModel):
    summary: str | None = None
    trips: list[_Item] = Field(default_factory=list)


@dataclass
class Explanation:
    summary: str | None = None
    items: dict[str, _Item] = field(default_factory=dict)


def _facts(trip: Trip) -> dict:
    return {
        "trip_id": trip.trip_id,
        "destination": trip.destination,
        "status": trip.status.value,
        "total_price_rub": str(trip.total_price),
        "nights": trip.hotel.nights,
        "travel_minutes": {
            "forth": trip.forth.duration_minutes,
            "back": trip.back.duration_minutes,
        },
        "transport": [trip.forth.transport_type, trip.back.transport_type],
        "transfers": {
            "forth": max(len(trip.forth.segments) - 1, 0),
            "back": max(len(trip.back.segments) - 1, 0),
        },
        "hotel": trip.hotel.hotel_name,
        "warnings": [i.message for i in trip.issues],
        "score_parts": trip.score_parts,
    }


async def explain(llm: LLM, criteria: SearchCriteria, trips: list[Trip]) -> Explanation:
    if not trips:
        return Explanation()
    payload = {
        "conditions": {
            "origin": criteria.origin,
            "travelers": criteria.travelers,
            "budget_rub": str(criteria.budget_rub),
            "max_travel_minutes": criteria.max_travel_minutes,
            "preferences": criteria.preferences,
        },
        "trips": [_facts(t) for t in trips],
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    response = await llm.complete(messages, purpose="explain", json_mode=True)
    try:
        parsed = _Explanation.model_validate(parse_json_object(response.content))
    except (ValueError, ValidationError):
        return Explanation()
    known = {t.trip_id for t in trips}
    items = {i.trip_id: i for i in parsed.trips if i.trip_id in known}
    for item in items.values():
        item.pros, item.cons = item.pros[:4], item.cons[:4]
    return Explanation(summary=parsed.summary, items=items)
