# Разработка: этапы 1-2 (без RAG)

## Запуск

```bash
uv sync
cp .env.example .env        # вписать DEEPSEEK_API_KEY
uv run pytest               # 73 теста, сеть и ключ не нужны
uv run streamlit run src/travel_decision/ui/app.py
```

## Структура

```text
src/travel_decision/
  adapters/mcp/       client.py (универсальный MCP-клиент), base.py (TravelProvider), tutu.py
  service/
    models.py         все модели: запрос, предложения, поездки, результат запуска
    llm.py            DeepSeekLLM, TracedLLM (трассировка и токены), parse_json_object
    understanding.py  LLM -> UserIntent (JSON + Pydantic, до 3 попыток)
    dates.py          относительные даты, недостающие параметры, уточняющий вопрос
    destinations.py   DestinationSource; пока LLMDestinationSource (замена RAG)
    toolkit.py        инструменты поиска, общие для обоих пайплайнов; лимиты и состояние
    trips.py          сборка поездок и проверки (valid / partial / not_feasible)
    ranking.py        формула оценки и выбор до 3 вариантов
    explain.py        LLM объясняет уже проверенные поездки
    trace.py          события трассировки и метрики
  pipelines/
    workflow.py       пайплайн 1: порядок шагов задан в коде
    react.py          пайплайн 2: LLM выбирает инструменты сама (5 инструментов, лимиты)
    factory.py        build_pipeline(kind, ...)
  ui/app.py           интерфейс разработчика
```

## Как устроено сравнение

Оба пайплайна используют один и тот же `TravelToolkit`, проверки, ранжирование и объяснение.
Различается только оркестрация поиска: в workflow её ведёт Python, в ReAct инструменты выбирает LLM.
Условия поиска (даты, бюджет, число людей, лимит дороги) агенту недоступны как аргументы.

## Что заменить на этапе 3 (RAG)

Реализовать `DestinationSource` поверх PostgreSQL + pgvector и подставить в
`pipelines/factory.py` вместо `LLMDestinationSource`. Остальной код менять не нужно.
