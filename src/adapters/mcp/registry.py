from .base import TravelProvider
from .tutu import TutuProvider

_PROVIDERS: dict[str, type[TravelProvider]] = {"tutu": TutuProvider}


def build_provider(name: str) -> TravelProvider:
    try:
        return _PROVIDERS[name]()
    except KeyError:
        raise ValueError(f"Неизвестный провайдер {name!r}. Есть: {sorted(_PROVIDERS)}")