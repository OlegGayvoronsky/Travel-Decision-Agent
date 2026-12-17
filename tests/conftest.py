import os
from datetime import date
from decimal import Decimal

import pytest

# Настройки читаются при импорте, ключ в тестах не нужен
os.environ.setdefault("DEEPSEEK_API_KEY", "test-key")

from travel_decision.service.models import TravelRequest  # noqa: E402


@pytest.fixture
def req() -> TravelRequest:
    return TravelRequest(
        origin="Москва",
        destination="Казань",
        travelers=2,
        duration_days=3,
        budget_rub=Decimal("50000"),
        max_travel_minutes=600,
        departure_date=date(2026, 12, 18),
        return_date=date(2026, 12, 21),
    )
