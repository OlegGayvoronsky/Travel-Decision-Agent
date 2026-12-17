"""Источник направлений.

Сейчас это временная замена RAG: направления предлагает LLM. На этапе 3 здесь появится
реализация поверх PostgreSQL + pgvector с тем же интерфейсом `DestinationSource`.
"""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from travel_decision.service.llm import LLM, LLMError, parse_json_object
from travel_decision.service.models import DestinationCandidate, SearchCriteria


class DestinationSource(Protocol):
    async def suggest(
        self, criteria: SearchCriteria, limit: int, exclude: Sequence[str] = ()
    ) -> list[DestinationCandidate]: ...


class _Suggestion(BaseModel):
    name: str = Field(min_length=1)
    reason: str | None = None


class _Suggestions(BaseModel):
    destinations: list[_Suggestion]


SYSTEM_PROMPT = """Ты подбираешь города для короткой поездки. Ответ: один JSON-объект вида \
{"destinations": [{"name": "...", "reason": "..."}]}. Больше ничего.

Правила:
- name: название города в именительном падеже, как в расписаниях («Нижний Новгород», «Казань»);
- reason: одно предложение, чем город подходит под пожелания, без цен и расписаний;
- города, куда реально добраться из города отправления за указанное время, \
с железнодорожным, автобусным или авиасообщением;
- лучшие варианты первыми; не повторяй города из списка исключений."""


class LLMDestinationSource:
    def __init__(self, llm: LLM):
        self.llm = llm

    async def suggest(
        self, criteria: SearchCriteria, limit: int, exclude: Sequence[str] = ()
    ) -> list[DestinationCandidate]:
        limit_minutes = criteria.max_travel_minutes
        brief = (
            f"Город отправления: {criteria.origin}\n"
            f"Даты: {criteria.departure_date.isoformat()} — {criteria.return_date.isoformat()} "
            f"({criteria.duration_days} дн.)\n"
            f"Путешественников: {criteria.travelers}\n"
            f"Пожелания: {', '.join(criteria.preferences) or 'не указаны'}\n"
            f"Время в дороге в одну сторону: "
            f"{'до ' + str(limit_minutes) + ' мин' if limit_minutes else 'без ограничения'}\n"
            f"Исключить: {', '.join(exclude) or 'нет'}\n"
            f"Сколько городов нужно: {limit}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": brief},
        ]
        last_error = ""
        for _ in range(2):
            response = await self.llm.complete(
                messages, purpose="suggest_destinations", json_mode=True
            )
            try:
                parsed = _Suggestions.model_validate(parse_json_object(response.content))
                break
            except (ValueError, ValidationError) as e:
                last_error = str(e)
                messages += [
                    {"role": "assistant", "content": response.content or ""},
                    {
                        "role": "user",
                        "content": f"Ответ не прошёл проверку: {last_error[:300]}. "
                        "Верни исправленный JSON.",
                    },
                ]
        else:
            raise LLMError(f"Не удалось получить список направлений: {last_error[:300]}")

        skip = {criteria.origin.casefold(), *(x.casefold() for x in exclude)}
        result: list[DestinationCandidate] = []
        for item in parsed.destinations:
            name = item.name.strip()
            if name.casefold() in skip:
                continue
            skip.add(name.casefold())
            result.append(DestinationCandidate(name=name, reason=item.reason, source="llm"))
            if len(result) >= limit:
                break
        return result
