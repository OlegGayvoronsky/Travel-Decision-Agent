"""LLM-клиент (DeepSeek через OpenAI-совместимый API) и обёртка с трассировкой."""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import AsyncOpenAI, OpenAIError

from travel_decision.config import Settings
from travel_decision.config import settings as default_settings
from travel_decision.service.trace import Trace


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON-строка как её вернула модель


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # сообщение ассистента в формате истории диалога (для следующего хода)
    message: dict[str, Any] = field(default_factory=dict)


class LLM(Protocol):
    async def complete(
        self,
        messages: list[dict],
        *,
        purpose: str,
        tools: list[dict] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse: ...


class DeepSeekLLM:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or default_settings
        if not self.settings.DEEPSEEK_API_KEY:
            raise LLMError("Не задан DEEPSEEK_API_KEY (файл .env)")
        self.client = AsyncOpenAI(
            api_key=self.settings.DEEPSEEK_API_KEY,
            base_url=self.settings.llm_url,
            timeout=self.settings.llm_timeout,
            max_retries=2,
        )

    async def complete(self, messages, *, purpose, tools=None, json_mode=False) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.settings.llm_name, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        thinking = self.settings.llm_thinking
        if thinking is True:
            kwargs["reasoning_effort"] = "high"
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        elif thinking is False:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            response = await self.client.chat.completions.create(**kwargs)
        except OpenAIError as e:
            raise LLMError(f"Ошибка LLM ({purpose}): {e}") from e
        if not response.choices:
            raise LLMError(f"LLM ({purpose}) вернула пустой ответ")

        msg = response.choices[0].message
        calls = [
            ToolCall(c.id, c.function.name, c.function.arguments or "{}")
            for c in (msg.tool_calls or [])
        ]
        reasoning = getattr(msg, "reasoning_content", None)
        history: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if calls:
            history["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        if (
            reasoning
        ):  # DeepSeek в режиме рассуждений требует вернуть его вместе с вызовами инструментов
            history["reasoning_content"] = reasoning
        usage = response.usage
        return LLMResponse(
            content=msg.content,
            tool_calls=calls,
            reasoning=reasoning,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            message=history,
        )


class TracedLLM:
    """Добавляет к любому LLM запись в трассировку и подсчёт токенов."""

    def __init__(self, inner: LLM, trace: Trace):
        self.inner = inner
        self.trace = trace

    async def complete(self, messages, *, purpose, tools=None, json_mode=False) -> LLMResponse:
        started = time.perf_counter()
        try:
            response = await self.inner.complete(
                messages, purpose=purpose, tools=tools, json_mode=json_mode
            )
        except Exception as e:
            self.trace.add(
                "error",
                f"llm:{purpose}",
                {"error": repr(e)},
                int((time.perf_counter() - started) * 1000),
            )
            raise
        m = self.trace.metrics
        m.llm_calls += 1
        m.prompt_tokens += response.prompt_tokens
        m.completion_tokens += response.completion_tokens
        self.trace.add(
            "llm",
            purpose,
            {
                "last_message": messages[-1],
                "messages_total": len(messages),
                "tools_offered": [t["function"]["name"] for t in tools or []],
                "content": response.content,
                "reasoning": response.reasoning,
                "tool_calls": [
                    {"name": c.name, "arguments": c.arguments} for c in response.tool_calls
                ],
                "tokens": [response.prompt_tokens, response.completion_tokens],
            },
            int((time.perf_counter() - started) * 1000),
        )
        return response


def parse_json_object(text: str | None) -> dict:
    """Достать JSON-объект из ответа модели (допускаем обёртку ```json и лишний текст вокруг)."""
    if not text:
        raise ValueError("пустой ответ")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("в ответе нет JSON-объекта")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("ожидался JSON-объект")
    return data
