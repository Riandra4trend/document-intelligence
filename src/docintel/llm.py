"""Typed seam over the model providers: Claude (Anthropic Messages API) here, Gemini in `docintel.gemini`.

Everything else depends on the `LLMClient` protocol, so tests run against a fake and the provider can be
swapped without touching ingestion, generation or evaluation. Content blocks use the Anthropic shape;
the Gemini adapter translates them.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, cast

import anthropic
import pydantic
from pydantic import BaseModel

from docintel.config import API_KEY_ENV, Effort, Provider, Settings, provider_for
from docintel.errors import ConfigurationError, LLMError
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
    # Gemini Developer API, Standard tier, November 2026. Output includes thinking tokens; implicit
    # caching has no write charge. These are the prices after the introductory rates end (Argon and
    # Carbon on 2026-12-01, 3.8 Flash on 2027-01-01), so costs before then are overstated, not hidden.
    "gemini-4-argon": (4.00, 20.00, 0.20, 0.0),
    "gemini-4-carbon": (4.00, 20.00, 0.20, 0.0),
    "gemini-4-neon": (3.00, 15.00, 0.15, 0.0),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075, 0.0),
    "gemini-3.8-flash": (1.50, 7.50, 0.15, 0.0),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03, 0.0),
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


def priced_model(reported: str, requested: str) -> str:
    """The model to cost a call as. A dated snapshot id or a server-side fallback can come back as a
    model we have no price for; it is then costed as the model we asked for rather than as $0."""
    return reported if reported in _PRICES_PER_MTOK else requested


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
        usage.cost_usd = estimate_cost_usd(priced_model(response.model, model), usage)
        return LLMResult(
            output=parsed,
            usage=usage,
            model=response.model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class RoutingLLM:
    """`LLMClient` that sends each request to the provider serving its model (see `provider_for`).

    A provider's client is created on first use, so a Claude-only setup never loads the Gemini SDK and
    a missing key is reported for the model that needs it.
    """

    def __init__(
        self, settings: Settings, clients: dict[Provider, LLMClient] | None = None
    ) -> None:
        self._settings = settings
        self._clients: dict[Provider, LLMClient] = dict(clients or {})
        self._lock = threading.Lock()  # vision transcription calls in parallel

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
        return self._client_for(model).structured(
            system=system,
            content=content,
            output_type=output_type,
            model=model,
            effort=effort,
            max_tokens=max_tokens,
        )

    def _client_for(self, model: str) -> LLMClient:
        provider = provider_for(model)
        with self._lock:
            client = self._clients.get(provider)
            if client is None:
                if not self._settings.has_key(provider):
                    raise ConfigurationError(
                        f"Model {model!r} needs {API_KEY_ENV[provider]}; set it in .env "
                        "(see .env.example)."
                    )
                client = self._clients[provider] = self._create(provider)
            return client

    def _create(self, provider: Provider) -> LLMClient:
        if provider == "gemini":
            from docintel.gemini import GeminiLLM

            return GeminiLLM(self._settings)
        return AnthropicLLM(self._settings)
