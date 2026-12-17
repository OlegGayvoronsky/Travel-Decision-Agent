"""DeepSeekLLM на подставном HTTP-транспорте: разбор ответа, tool calls, параметры запроса."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from travel_decision.config import Settings
from travel_decision.service.llm import DeepSeekLLM, LLMError, parse_json_object


def completion(message: dict) -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def make_llm(handler, **settings) -> tuple[DeepSeekLLM, list[dict]]:
    sent: list[dict] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return handler(request)

    llm = DeepSeekLLM(Settings(DEEPSEEK_API_KEY="k", _env_file=None, **settings))
    llm.client = AsyncOpenAI(
        api_key="k",
        base_url="https://fake.local/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(wrapped)),
        max_retries=0,
    )
    return llm, sent


async def test_tool_calls_reasoning_and_usage_are_parsed():
    message = {
        "role": "assistant",
        "content": "ищу",
        "reasoning_content": "подумал",
        "tool_calls": [
            {
                "id": "call1",
                "type": "function",
                "function": {"name": "search_hotels", "arguments": '{"destination": "Казань"}'},
            }
        ],
    }
    llm, sent = make_llm(lambda r: httpx.Response(200, json=completion(message)), llm_thinking=True)
    tools = [
        {
            "type": "function",
            "function": {"name": "search_hotels", "parameters": {"type": "object"}},
        }
    ]
    response = await llm.complete([{"role": "user", "content": "hi"}], purpose="t", tools=tools)

    assert response.tool_calls[0].name == "search_hotels"
    assert json.loads(response.tool_calls[0].arguments) == {"destination": "Казань"}
    assert (response.prompt_tokens, response.completion_tokens) == (11, 7)
    assert response.reasoning == "подумал"
    # в историю возвращаем и tool_calls, и reasoning_content
    assert response.message["tool_calls"][0]["id"] == "call1"
    assert response.message["reasoning_content"] == "подумал"
    body = sent[0]
    assert body["tool_choice"] == "auto" and body["tools"] == tools
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"


async def test_json_mode_and_thinking_disabled():
    llm, sent = make_llm(
        lambda r: httpx.Response(200, json=completion({"role": "assistant", "content": "{}"})),
        llm_thinking=False,
    )
    await llm.complete([{"role": "user", "content": "json"}], purpose="t", json_mode=True)
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert sent[0]["thinking"] == {"type": "disabled"} and "tools" not in sent[0]


async def test_thinking_params_omitted_by_default():
    llm, sent = make_llm(
        lambda r: httpx.Response(200, json=completion({"role": "assistant", "content": "ok"}))
    )
    await llm.complete([{"role": "user", "content": "x"}], purpose="t")
    assert "thinking" not in sent[0] and "reasoning_effort" not in sent[0]


async def test_http_error_becomes_llm_error():
    llm, _ = make_llm(lambda r: httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(LLMError, match="understand"):
        await llm.complete([{"role": "user", "content": "x"}], purpose="understand")


def test_missing_key_is_reported():
    with pytest.raises(LLMError, match="DEEPSEEK_API_KEY"):
        DeepSeekLLM(Settings(DEEPSEEK_API_KEY=None, _env_file=None))


@pytest.mark.parametrize(
    "text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Вот ответ: {"a": 1} спасибо']
)
def test_parse_json_object_tolerates_wrappers(text):
    assert parse_json_object(text) == {"a": 1}


@pytest.mark.parametrize("text", [None, "", "нет json", "[1, 2]"])
def test_parse_json_object_rejects_garbage(text):
    with pytest.raises(ValueError):
        parse_json_object(text)
