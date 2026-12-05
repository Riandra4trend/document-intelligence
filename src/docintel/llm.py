"""Typed seam over the LLM providers (Anthropic Messages API, Google Gemini API).

Everything else depends on the `LLMClient` protocol, so tests run against a fake and the provider can be
swapped without touching ingestion, generation or evaluation.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, cast

import anthropic
import httpx
import httpx2
import pydantic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

from docintel.config import Effort, Settings
from docintel.errors import LLMError
from docintel.models import TokenUsage

logger = logging.getLogger(__name__)

OutputT = TypeVar("OutputT", bound=BaseModel)
ContentBlock = dict[str, Any]

# If the requested model declines for policy reasons, the API retries on its recommended fallback model.
# On models without fallback support the request simply runs alone, so this is safe to always send.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens: input, output, cache read, cache write (5-minute TTL). Anthropic list prices,
# October 2026 — update here if pricing changes.
_PRICES_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    # Gemini list prices, November 2026; implicit cache reads are billed at 5% of input, writes are free.
    "gemini-4-carbon": (4.00, 20.00, 0.20, 0.0),
    "gemini-4-neon": (3.00, 15.00, 0.15, 0.0),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075, 0.0),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.015, 0.0),
}


@dataclass(frozen=True)
class LLMResult(Generic[OutputT]):
    output: OutputT
    usage: TokenUsage
    model: str
    latency_ms: float


class LLMClient(Protocol):
    def structured(
        self,
        *,
        system: str,
        content: Sequence[ContentBlock],
        output_type: type[OutputT],
        model: str,
        effort: Effort,
        max_tokens: int = 16_000,
    ) -> LLMResult[OutputT]:
        """Run one single-turn request and return its output validated against ``output_type``."""
        ...


def text_block(text: str, *, cache: bool = False) -> ContentBlock:
    """A text content block; ``cache`` marks it as the end of a reusable prompt-cache prefix."""
    block: ContentBlock = {"type": "text", "text": text}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def png_block(png: bytes) -> ContentBlock:
    data = base64.standard_b64encode(png).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _raise_for_stop_reason(payload: object, max_tokens: int) -> None:
    if not isinstance(payload, dict):
        return  # let parsing report the malformed body
    stop_reason = payload.get("stop_reason")
    if stop_reason == "refusal":
        category = (payload.get("stop_details") or {}).get("category")
        raise LLMError(f"The model declined the request (safety category: {category}).")
    if stop_reason == "max_tokens":
        raise LLMError(f"Model output was cut off at max_tokens={max_tokens}.")


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    prices = _PRICES_PER_MTOK.get(model)
    if prices is None:
        logger.warning("No price configured for model %r; reporting cost as 0.", model)
        return 0.0
    input_price, output_price, read_price, write_price = prices
    total = (
        usage.input_tokens * input_price
        + usage.output_tokens * output_price
        + usage.cache_read_tokens * read_price
        + usage.cache_write_tokens * write_price
    )
    return total / 1_000_000


class AnthropicLLM:
    """`LLMClient` backed by Claude: structured outputs, prompt caching and refusal fallbacks."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        key = settings.anthropic_api_key
        self._client = client or anthropic.Anthropic(
            api_key=key.get_secret_value() if key is not None else None,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,  # SDK retries 408/409/429/5xx with backoff
        )

    def structured(
        self,
        *,
        system: str,
        content: Sequence[ContentBlock],
        output_type: type[OutputT],
        model: str,
        effort: Effort,
        max_tokens: int = 16_000,
    ) -> LLMResult[OutputT]:
        started = time.perf_counter()
        try:
            # The raw response lets us read stop_reason *before* the SDK validates the JSON: a reply
            # cut off at max_tokens or declined mid-way is not valid JSON and would otherwise surface
            # as a bare pydantic error instead of a clear LLMError.
            raw = self._client.beta.messages.with_raw_response.parse(
                model=model,
                max_tokens=max_tokens,
                # The system prompt is static per purpose, so it is cached across questions.
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=cast(Any, [{"role": "user", "content": list(content)}]),
                output_format=output_type,
                output_config={"effort": effort},
                betas=[_FALLBACK_BETA],
                fallbacks="default",
            )
            _raise_for_stop_reason(raw.json(), max_tokens)
            response = raw.parse()
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the credentials; check ANTHROPIC_API_KEY.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(
                "Anthropic rate limit still exceeded after retries; retry later."
            ) from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise LLMError("Could not reach the Anthropic API (network error or timeout).") from exc
        except (pydantic.ValidationError, anthropic.AnthropicError) as exc:
            raise LLMError(f"The model's reply could not be used ({type(exc).__name__}).") from exc

        parsed = response.parsed_output
        if parsed is None:
            raise LLMError("The model returned no structured output.")

        reported = response.usage
        usage = TokenUsage(
            input_tokens=reported.input_tokens,
            output_tokens=reported.output_tokens,
            cache_read_tokens=reported.cache_read_input_tokens or 0,
            cache_write_tokens=reported.cache_creation_input_tokens or 0,
        )
        # A dated snapshot id or a server-side fallback can come back as a model we have no price
        # for; cost it as the model we asked for rather than reporting $0.
        priced_as = response.model if response.model in _PRICES_PER_MTOK else model
        usage.cost_usd = estimate_cost_usd(priced_as, usage)
        return LLMResult(
            output=parsed,
            usage=usage,
            model=response.model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


# Every current Gemini model accepts low/medium/high; the deeper settings fold into "high".
_GEMINI_THINKING: dict[str, genai_types.ThinkingLevel] = {
    "low": genai_types.ThinkingLevel.LOW,
    "medium": genai_types.ThinkingLevel.MEDIUM,
    "high": genai_types.ThinkingLevel.HIGH,
    "xhigh": genai_types.ThinkingLevel.HIGH,
    "max": genai_types.ThinkingLevel.HIGH,
}
_GEMINI_BLOCKED = {
    genai_types.FinishReason.SAFETY,
    genai_types.FinishReason.PROHIBITED_CONTENT,
    genai_types.FinishReason.BLOCKLIST,
    genai_types.FinishReason.SPII,
}


def _gemini_part(block: ContentBlock) -> genai_types.Part:
    if block["type"] == "text":
        return genai_types.Part.from_text(text=block["text"])
    if block["type"] == "image":
        source = block["source"]
        return genai_types.Part.from_bytes(
            data=base64.standard_b64decode(source["data"]), mime_type=source["media_type"]
        )
    raise LLMError(f"Unsupported content block type for Gemini: {block['type']!r}.")


class GeminiLLM:
    """`LLMClient` backed by Gemini: JSON-schema structured output; caching is implicit server-side."""

    def __init__(self, settings: Settings, client: genai.Client | None = None) -> None:
        key = settings.gemini_api_key
        self._client = client or genai.Client(
            api_key=key.get_secret_value() if key is not None else None,
            http_options=genai_types.HttpOptions(
                timeout=int(settings.llm_timeout_s * 1000),
                retry_options=genai_types.HttpRetryOptions(attempts=settings.llm_max_retries + 1),
            ),
        )

    def structured(
        self,
        *,
        system: str,
        content: Sequence[ContentBlock],
        output_type: type[OutputT],
        model: str,
        effort: Effort,
        max_tokens: int = 16_000,
    ) -> LLMResult[OutputT]:
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=[
                    genai_types.Content(role="user", parts=[_gemini_part(b) for b in content])
                ],
                config=genai_types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                    response_json_schema=output_type.model_json_schema(),
                    thinking_config=genai_types.ThinkingConfig(
                        thinking_level=_GEMINI_THINKING[effort]
                    ),
                ),
            )
        except genai_errors.ClientError as exc:
            if exc.code in (401, 403):
                raise LLMError("Gemini rejected the credentials; check GEMINI_API_KEY.") from exc
            if exc.code == 429:
                raise LLMError(
                    "Gemini rate limit still exceeded after retries; retry later."
                ) from exc
            raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except genai_errors.APIError as exc:
            raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except (httpx.HTTPError, httpx2.HTTPError) as exc:  # includes timeouts; genai uses either
            raise LLMError("Could not reach the Gemini API (network error or timeout).") from exc

        feedback = response.prompt_feedback
        if feedback is not None and feedback.block_reason is not None:
            raise LLMError(
                f"The model declined the request (block reason: {feedback.block_reason})."
            )
        finish = response.candidates[0].finish_reason if response.candidates else None
        if finish in _GEMINI_BLOCKED:
            raise LLMError(f"The model declined the request (finish reason: {finish}).")
        if finish == genai_types.FinishReason.MAX_TOKENS:
            raise LLMError(f"Model output was cut off at max_tokens={max_tokens}.")
        if not response.text:
            raise LLMError("The model returned no structured output.")
        try:
            parsed = output_type.model_validate_json(response.text)
        except pydantic.ValidationError as exc:
            raise LLMError(f"The model's reply could not be used ({type(exc).__name__}).") from exc

        meta = response.usage_metadata
        cached = (meta.cached_content_token_count or 0) if meta else 0
        usage = TokenUsage(
            input_tokens=((meta.prompt_token_count or 0) - cached) if meta else 0,
            # Thinking tokens are billed as output.
            output_tokens=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0))
            if meta
            else 0,
            cache_read_tokens=cached,
        )
        usage.cost_usd = estimate_cost_usd(model, usage)
        return LLMResult(
            output=parsed,
            usage=usage,
            model=response.model_version or model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
