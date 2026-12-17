class AdapterError(Exception):
    """Базовая ошибка адаптера."""


class McpConnectionError(AdapterError):
    """Не удалось подключиться или вызов завершился таймаутом."""


class McpToolNotFound(AdapterError):
    """Инструмента нет на сервере."""


class McpArgumentsError(AdapterError):
    """Аргументы не прошли проверку."""


class McpToolError(AdapterError):
    """Сервер вернул isError=True."""


class McpResponseError(AdapterError):
    """Ответ пришёл, но его не удалось разобрать."""
