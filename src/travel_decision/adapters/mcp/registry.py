from travel_decision.config import Settings
from travel_decision.config import settings as default_settings

from .base import TravelProvider
from .client import McpClient
from .tutu import TutuProvider

_PROVIDERS: dict[str, type[TravelProvider]] = {"tutu": TutuProvider}


def build_provider(name: str, settings: Settings | None = None) -> TravelProvider:
    """Новый провайдер со своим MCP-клиентом (один на запуск, чтобы трассировка была раздельной)."""
    settings = settings or default_settings
    try:
        cls = _PROVIDERS[name]
    except KeyError:
        raise ValueError(f"Неизвестный провайдер {name!r}. Есть: {sorted(_PROVIDERS)}") from None
    client = McpClient(settings.mcp_url, token=settings.mcp_token, timeout=settings.mcp_timeout)
    return cls(client)
