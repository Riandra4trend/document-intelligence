"""The Gemini adapter against a mocked HTTP transport: no network, real SDK request/response handling."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel

from docintel.config import GEMINI_DEFAULT_MODEL, Settings
from docintel.llm import GeminiLLM, LLMError, estimate_cost_usd, png_block, text_block


class Verdict(BaseModel):
    verdict: str


def _llm(
    text: str,
    *,
    finish_reason: str = "STOP",
    status: int = 200,
    requests: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> GeminiLLM:
    body = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish_reason}
        ],
        "usageMetadata": {
            "promptTokenCount": 1_000,
            "cachedContentTokenCount": 200,
            "candidatesTokenCount": 100,
            "thoughtsTokenCount": 50,
        },
        "modelVersion": "gemini-4-carbon",
        **extra,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(json.loads(request.content))
        if status != 200:
            return httpx2.Response(status, json={"error": {"code": status, "message": "nope"}})
        return httpx2.Response(200, json=body)

    client = genai.Client(
        api_key="test-key",
        http_options=genai_types.HttpOptions(
            httpx_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )
    return GeminiLLM(Settings(_env_file=None), client=client)  # type: ignore[call-arg]


def _call(llm: GeminiLLM, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "system": "s",
        "content": [text_block("q", cache=True)],
        "output_type": Verdict,
        "model": "gemini-4-carbon",
        "effort": "medium",
    }
    return llm.structured(**{**kwargs, **overrides})


def test_valid_structured_output_is_parsed_and_costed() -> None:
    result = _call(_llm(json.dumps({"verdict": "ok"})))
    assert result.output == Verdict(verdict="ok")
    assert result.model == "gemini-4-carbon"
    usage = result.usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (800, 200, 150)
    assert usage.cost_usd == pytest.approx((800 * 4 + 200 * 0.2 + 150 * 20) / 1_000_000)
    assert usage.cost_usd == estimate_cost_usd("gemini-4-carbon", usage)


def test_request_carries_system_schema_thinking_and_image() -> None:
    sent: list[dict[str, Any]] = []
    llm = _llm(json.dumps({"verdict": "ok"}), requests=sent)
    _call(llm, content=[text_block("q"), png_block(b"\x89PNG")], effort="xhigh")
    request = sent[0]
    assert request["systemInstruction"]["parts"][0]["text"] == "s"
    parts = request["contents"][0]["parts"]
    assert parts[0] == {"text": "q"}
    assert parts[1]["inlineData"]["mime_type"] == "image/png"
    config = request["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["properties"]["verdict"]["type"] == "string"
    assert config["thinkingConfig"]["thinking_level"] == "HIGH"


def test_output_cut_off_at_max_tokens_is_an_llm_error() -> None:
    with pytest.raises(LLMError, match="max_tokens"):
        _call(_llm('{"verd', finish_reason="MAX_TOKENS"))


def test_malformed_output_is_an_llm_error_not_a_validation_error() -> None:
    with pytest.raises(LLMError, match="could not be used"):
        _call(_llm("not json at all"))


def test_safety_block_is_an_llm_error() -> None:
    with pytest.raises(LLMError, match="declined"):
        _call(_llm("", finish_reason="SAFETY"))


def test_bad_credentials_name_the_gemini_key() -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        _call(_llm("", status=403))


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for var in ("LLM_PROVIDER", "ANSWER_MODEL", "VISION_MODEL", "JUDGE_MODEL"):
        monkeypatch.delenv(f"DOCINTEL_{var}", raising=False)
    return monkeypatch


def test_auto_provider_prefers_anthropic_then_gemini(clean_env: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).provider == "anthropic"  # type: ignore[call-arg]
    clean_env.setenv("GEMINI_API_KEY", "g")
    gemini = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (gemini.provider, gemini.has_llm_credentials) == ("gemini", True)
    assert gemini.answer_model == gemini.vision_model == gemini.judge_model == GEMINI_DEFAULT_MODEL
    clean_env.setenv("ANTHROPIC_API_KEY", "a")
    both = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (both.provider, both.answer_model) == ("anthropic", "claude-opus-5-5")


def test_explicit_provider_and_model_win(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("ANTHROPIC_API_KEY", "a")
    clean_env.setenv("DOCINTEL_LLM_PROVIDER", "gemini")
    clean_env.setenv("DOCINTEL_ANSWER_MODEL", "gemini-4-carbon")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.provider == "gemini"
    assert not settings.has_llm_credentials  # the Anthropic key does not count for Gemini
    assert settings.answer_model == "gemini-4-carbon"
    assert settings.vision_model == GEMINI_DEFAULT_MODEL
