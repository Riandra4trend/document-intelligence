"""The Claude adapter against a mocked HTTP transport: no network, real SDK parsing."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from docintel.config import Settings
from docintel.llm import AnthropicLLM, LLMError, estimate_cost_usd, text_block


class Verdict(BaseModel):
    verdict: str


def _llm(text: str, *, stop_reason: str = "end_turn", **extra: Any) -> AnthropicLLM:
    body = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1_000, "output_tokens": 100},
        **extra,
    }
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=body))
    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    return AnthropicLLM(settings, client=client)


def _call(llm: AnthropicLLM) -> Any:
    return llm.structured(
        system="s",
        content=[text_block("q")],
        output_type=Verdict,
        model="claude-opus-5-5",
        effort="low",
    )


def test_valid_structured_output_is_parsed_and_costed() -> None:
    result = _call(_llm(json.dumps({"verdict": "ok"})))
    assert result.output == Verdict(verdict="ok")
    assert result.usage.cost_usd == pytest.approx((1_000 * 4 + 100 * 20) / 1_000_000)


def test_an_unpriced_response_model_is_costed_as_the_requested_model() -> None:
    result = _call(_llm(json.dumps({"verdict": "ok"}), model="claude-opus-5-5-20261101"))
    assert result.usage.cost_usd > 0
    assert result.usage.cost_usd == estimate_cost_usd("claude-opus-5-5", result.usage)


def test_output_cut_off_at_max_tokens_is_an_llm_error() -> None:
    with pytest.raises(LLMError, match="max_tokens"):
        _call(_llm('{"verd', stop_reason="max_tokens"))


def test_malformed_output_is_an_llm_error_not_a_validation_error() -> None:
    with pytest.raises(LLMError, match="could not be used"):
        _call(_llm("not json at all"))


def test_refusal_is_an_llm_error_with_its_category() -> None:
    llm = _llm("", stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"})
    with pytest.raises(LLMError, match="cyber"):
        _call(llm)
