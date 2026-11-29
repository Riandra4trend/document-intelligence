"""The Gemini adapter against a mocked HTTP transport: no network, real SDK request building and parsing."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from google import genai
from google.genai import types
from pydantic import BaseModel

from docintel.config import Settings
from docintel.gemini import GeminiLLM, response_schema, thinking_config
from docintel.generation.prompts import DraftAnswer
from docintel.llm import LLMError, estimate_cost_usd, png_block, text_block


class Verdict(BaseModel):
    verdict: str


def _body(text: str, *, finish: str = "STOP", **extra: Any) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}
        ],
        "usageMetadata": {
            "promptTokenCount": 5_000,
            "cachedContentTokenCount": 4_000,
            "candidatesTokenCount": 100,
            "thoughtsTokenCount": 300,
        },
        "modelVersion": "gemini-4-argon",
        **extra,
    }


def _llm(
    body: dict[str, Any], *, status: int = 200, requests: list[dict[str, Any]] | None = None
) -> GeminiLLM:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx2.Response(status, json=body)

    client = genai.Client(
        api_key="test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    return GeminiLLM(Settings(_env_file=None), client=client)  # type: ignore[call-arg]


def _call(llm: GeminiLLM, model: str = "gemini-4-argon") -> Any:
    return llm.structured(
        system="s", content=[text_block("q")], output_type=Verdict, model=model, effort="medium"
    )


def test_valid_structured_output_is_parsed_and_costed() -> None:
    result = _call(_llm(_body(json.dumps({"verdict": "ok"}))))
    assert result.output == Verdict(verdict="ok")
    assert result.model == "gemini-4-argon"
    # Cached tokens are split out of the prompt count; thinking tokens are billed as output.
    assert (result.usage.input_tokens, result.usage.cache_read_tokens) == (1_000, 4_000)
    assert result.usage.output_tokens == 400
    assert result.usage.cost_usd == pytest.approx((1_000 * 4 + 400 * 20 + 4_000 * 0.2) / 1e6)


def test_request_carries_system_schema_thinking_and_image() -> None:
    requests: list[dict[str, Any]] = []
    answer = {
        "status": "answered",
        "answer": "a",
        "citations": [],
        "conflicts": [],
        "calculation": "",
    }
    llm = _llm(_body(json.dumps(answer)), requests=requests)
    llm.structured(
        system="the system prompt",
        content=[png_block(b"png-bytes"), text_block("sources", cache=True), text_block("q")],
        output_type=DraftAnswer,
        model="gemini-4-argon",
        effort="low",
    )
    (sent,) = requests
    assert sent["systemInstruction"]["parts"] == [{"text": "the system prompt"}]
    parts = sent["contents"][0]["parts"]
    assert parts[0]["inlineData"]["mime_type"] == "image/png"
    assert parts[1:] == [{"text": "sources"}, {"text": "q"}]  # cache_control is not sent
    config = sent["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert list(config["thinkingConfig"].values()) == ["LOW"]  # the SDK picks the key spelling
    assert "$ref" not in json.dumps(config["responseJsonSchema"])


def test_nested_models_are_inlined_in_the_schema() -> None:
    schema = response_schema(DraftAnswer)
    assert "$defs" not in schema
    citation = schema["properties"]["citations"]["items"]
    assert citation["required"] == ["source_id", "quote"]


def test_effort_maps_to_the_levels_each_model_accepts() -> None:
    assert thinking_config("gemini-4-argon", "max") == types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.HIGH
    )
    assert thinking_config("gemini-4-neon", "xhigh") == types.ThinkingConfig(
        thinking_level=types.ThinkingLevel.XHIGH
    )
    assert thinking_config("gemini-2.5-flash", "medium") is None


def test_an_unpriced_response_model_is_costed_as_the_requested_model() -> None:
    body = _body(json.dumps({"verdict": "ok"}), modelVersion="gemini-4-argon-001")
    result = _call(_llm(body))
    assert result.model == "gemini-4-argon-001"
    assert result.usage.cost_usd == estimate_cost_usd("gemini-4-argon", result.usage)


def test_output_cut_off_at_max_tokens_is_an_llm_error() -> None:
    with pytest.raises(LLMError, match="max_tokens"):
        _call(_llm(_body('{"verd', finish="MAX_TOKENS")))


def test_malformed_output_is_an_llm_error_not_a_validation_error() -> None:
    with pytest.raises(LLMError, match="could not be used"):
        _call(_llm(_body("not json at all")))


def test_safety_stop_is_a_declined_request() -> None:
    with pytest.raises(LLMError, match=r"declined.*SAFETY"):
        _call(_llm(_body("", finish="SAFETY")))


def test_blocked_prompt_is_a_declined_request() -> None:
    body = {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "usageMetadata": {}}
    with pytest.raises(LLMError, match=r"declined.*PROHIBITED_CONTENT"):
        _call(_llm(body))


def test_an_invalid_key_is_reported_as_a_credentials_error() -> None:
    error = {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}}
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        _call(_llm(error, status=400))


def test_rate_limit_after_retries_is_an_llm_error() -> None:
    error = {"error": {"code": 429, "message": "Quota exceeded.", "status": "RESOURCE_EXHAUSTED"}}
    with pytest.raises(LLMError, match="rate limit"):
        _call(_llm(error, status=429))
