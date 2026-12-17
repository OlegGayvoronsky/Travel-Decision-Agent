from abc import ABC, abstractmethod
from enum import StrEnum

from travel_decision.service.models import HotelOffer, TransportOffer, TravelRequest


class TransportType(StrEnum):
    ANY = "any"
    AVIA = "avia"
    BUS = "bus"
    ETRAIN = "etrain"
    RAIL = "rail"


class Leg(StrEnum):
    FORTH = "forth"
    BACK = "back"


class TravelProvider(ABC):
    name: str

    async def __aenter__(self):
        """Открыть ресурсы на время одного запуска (по умолчанию ничего не нужно)."""
        return self

    async def __aexit__(self, *exc_info) -> None:
        return None

    @abstractmethod
    async def search_transport(
        self,
        request: TravelRequest,
        leg: Leg,
        transport_type: TransportType = TransportType.ANY,
    ) -> list[TransportOffer]: ...

    @abstractmethod
    async def search_hotels(self, request: TravelRequest) -> list[HotelOffer]: ...
