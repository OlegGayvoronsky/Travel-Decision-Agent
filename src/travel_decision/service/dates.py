"""Даты и условия поиска: относительные даты считает Python, а не LLM (design, шаг 2)."""

from dataclasses import dataclass, field
from datetime import date, timedelta

from pydantic import ValidationError

from travel_decision.service.models import SearchCriteria, UserIntent

MIN_DAYS = 2  # минимум одна ночь: в отеле nights >= 1


def next_weekday(today: date, weekday: int) -> date:
    """Ближайший день недели строго после сегодняшнего (Пн=0 ... Вс=6)."""
    return today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1)


def nearest_weekend_departure(today: date, duration_days: int | None) -> date:
    """«Ближайшие выходные»: поездка на 3 дня и больше стартует в пятницу, короче в субботу."""
    return next_weekday(today, 4 if (duration_days or 0) >= 3 else 5)


@dataclass
class Resolution:
    criteria: SearchCriteria | None = None
    missing: list[str] = field(default_factory=list)  # чего не хватает
    problems: list[str] = field(default_factory=list)  # что противоречит друг другу
    assumptions: list[str] = field(default_factory=list)  # что мы подставили сами
    intent: UserIntent | None = None  # intent с вычисленными датами

    @property
    def ok(self) -> bool:
        return self.criteria is not None


def clarification_question(res: Resolution) -> str:
    parts = []
    if res.missing:
        parts.append("Уточните, пожалуйста: " + ", ".join(res.missing) + ".")
    if res.problems:
        parts.append(" ".join(res.problems))
    return " ".join(parts)


def resolve(intent: UserIntent, today: date) -> Resolution:
    """Превратить то, что извлекла LLM, в проверенные условия поиска или список вопросов."""
    intent = intent.model_copy(deep=True)
    res = Resolution(intent=intent)
    duration = intent.duration_days

    if intent.relative_dates == "nearest_weekend" and intent.departure_date is None:
        intent.departure_date = nearest_weekend_departure(today, duration)
        res.assumptions.append(
            f"«Ближайшие выходные»: отправление {intent.departure_date:%d.%m.%Y} "
            f"({'пятница' if intent.departure_date.weekday() == 4 else 'суббота'})."
        )
    dep, ret = intent.departure_date, intent.return_date

    if dep and ret:
        if ret <= dep:
            res.problems.append("Дата возвращения должна быть позже даты отправления.")
        else:
            duration = (ret - dep).days + 1
    elif dep and duration:
        if duration < MIN_DAYS:
            res.problems.append(f"Минимальная поездка с ночёвкой — {MIN_DAYS} дня.")
        else:
            ret = dep + timedelta(days=duration - 1)
    elif dep and not duration:
        res.missing.append("продолжительность поездки или дату возвращения")

    if dep is None:
        res.missing.append("дату отправления")
    elif dep < today:
        res.problems.append(f"Дата отправления {dep:%d.%m.%Y} уже прошла.")

    if not intent.origin:
        res.missing.append("город отправления")
    if intent.budget_rub is None:
        res.missing.append("бюджет в рублях на всю поездку")

    travelers = intent.travelers
    if travelers is None:
        travelers = 1
        res.assumptions.append("Число путешественников не указано: считаем 1.")
    if intent.max_travel_minutes is not None:
        res.assumptions.append(
            "Ограничение времени в дороге применяется к каждому направлению "
            "(туда и обратно) отдельно."
        )

    if res.missing or res.problems:
        return res
    try:
        res.criteria = SearchCriteria(
            origin=intent.origin,
            travelers=travelers,
            duration_days=duration,
            budget_rub=intent.budget_rub,
            max_travel_minutes=intent.max_travel_minutes,
            preferences=intent.preferences,
            departure_date=dep,
            return_date=ret,
            transport_types=list(intent.transport_types),
        )
    except ValidationError as e:
        res.problems.append(f"Некорректные условия поиска: {e.errors()[0]['msg']}")
    intent.duration_days, intent.return_date = duration, ret
    return res
