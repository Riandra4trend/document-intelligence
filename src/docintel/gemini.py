"""`LLMClient` backed by Gemini (Gemini Developer API, `generateContent`, through google-genai).

It takes the same Anthropic-shaped content blocks as the Claude adapter (text and base64 images).
`cache_control` markers are dropped: Gemini caches a repeated prompt prefix on its own (implicit
caching, prompts of 4,096 tokens or more), and the prompts already put the stable parts first.
"""

from __future__ import annotations

import base64
import importlib
import time
from collections.abc import Sequence
from typing import Any

import pydantic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from docintel.config import Effort, Settings
from docintel.errors import LLMError
from docintel.llm import ContentBlock, LLMResult, OutputT, estimate_cost_usd, priced_model
from docintel.models import TokenUsage

# Gemini 4 Argon, Carbon and 3.8 Flash accept low/medium/high; only these also accept xhigh.
_XHIGH_MODELS = ("gemini-4-neon", "gemini-4-hydrogen")

# Finish reasons meaning the reply was withheld rather than finished or truncated.
_BLOCKED = frozenset(
    {
        types.FinishReason.SAFETY,
        types.FinishReason.PROHIBITED_CONTENT,
        types.FinishReason.BLOCKLIST,
        types.FinishReason.SPII,
        types.FinishReason.RECITATION,
        types.FinishReason.IMAGE_SAFETY,
        types.FinishReason.IMAGE_PROHIBITED_CONTENT,
        types.FinishReason.IMAGE_RECITATION,
        types.FinishReason.MODEL_ARMOR,
    }
)


def _network_errors() -> tuple[type[Exception], ...]:
    # The SDK sends through httpx or httpx2, whichever is installed, and lets transport errors
    # (connection failures and timeouts) through after its own retries.
    found: list[type[Exception]] = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except ImportError:
            continue
    return tuple(found)


_NETWORK_ERRORS = _network_errors()


def thinking_config(model: str, effort: Effort) -> types.ThinkingConfig | None:
    """Map the shared effort scale onto Gemini's thinking levels."""
    if model.startswith("gemini-2"):
        return None  # 2.x models take a token budget, not a level; keep their default
    if effort in ("xhigh", "max"):
        level = "XHIGH" if model.startswith(_XHIGH_MODELS) else "HIGH"
    else:
        level = effort.upper()
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel[level])


def response_schema(output_type: type[pydantic.BaseModel]) -> dict[str, Any]:
    """The output type's JSON schema with every `$ref` inlined.

    Gemini documents `$ref` only for recursive schemas, while pydantic emits `$defs` for any nested
    model, so the references are resolved here. None of our output types is recursive.
    """
    schema = output_type.model_json_schema()
    definitions: dict[str, Any] = schema.get("$defs", {})

    def inline(node: Any, seen: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [inline(item, seen) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.removeprefix("#/$defs/")
            if name in seen:
                raise ValueError(f"{output_type.__name__} is recursive through {name}")
            resolved = inline(definitions[name], seen | {name})
            siblings = {key: inline(value, seen) for key, value in node.items() if key != "$ref"}
            return {**resolved, **siblings}
        return {key: inline(value, seen) for key, value in node.items() if key != "$defs"}

    result: dict[str, Any] = inline(schema, frozenset())
    return result


def _part(block: ContentBlock) -> types.Part:
    if block["type"] == "text":
        return types.Part.from_text(text=block["text"])
    if block["type"] == "image" and block["source"]["type"] == "base64":
        source = block["source"]
        return types.Part.from_bytes(
            data=base64.standard_b64decode(source["data"]), mime_type=source["media_type"]
        )
    raise ValueError(f"Unsupported content block for Gemini: {block['type']!r}")


def _raise_for_finish(response: types.GenerateContentResponse, max_tokens: int) -> None:
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason:
        raise LLMError(f"The model declined the request (block reason: {feedback.block_reason}).")
    if not response.candidates:
        raise LLMError("The model returned no candidates.")
    reason = response.candidates[0].finish_reason
    if reason == types.FinishReason.MAX_TOKENS:
        raise LLMError(f"Model output was cut off at max_tokens={max_tokens}.")
    if reason in _BLOCKED:
        raise LLMError(f"The model declined the request (finish reason: {reason}).")


def _usage(metadata: types.GenerateContentResponseUsageMetadata | None) -> TokenUsage:
    if metadata is None:
        return TokenUsage()
    cached = metadata.cached_content_token_count or 0
    return TokenUsage(
        # The prompt count includes the cached tokens, which are billed at the cache-read price.
        input_tokens=max((metadata.prompt_token_count or 0) - cached, 0),
        # Thinking tokens are reported apart from the reply and billed as output.
        output_tokens=(metadata.candidates_token_count or 0) + (metadata.thoughts_token_count or 0),
        cache_read_tokens=cached,
    )


def _api_error(exc: genai_errors.APIError) -> LLMError:
    message = exc.message or exc.status or ""
    if exc.code in (401, 403) or "API key" in message:  # an invalid key comes back as a 400
        return LLMError("Gemini rejected the credentials; check GEMINI_API_KEY.")
    if exc.code == 429:
        return LLMError("Gemini rate limit still exceeded after retries; retry later.")
    return LLMError(f"Gemini API error {exc.code}: {message}")


class GeminiLLM:
    """`LLMClient` backed by Gemini: JSON-schema structured output and thinking levels."""

    def __init__(self, settings: Settings, client: genai.Client | None = None) -> None:
        key = settings.gemini_api_key
        self._client = client or genai.Client(
            vertexai=False,  # the Developer API, even if GOOGLE_GENAI_USE_VERTEXAI is set
            api_key=key.get_secret_value() if key is not None else None,
            http_options=types.HttpOptions(
                timeout=int(settings.llm_timeout_s * 1000),  # milliseconds, per attempt
                # The SDK retries 408/429/5xx with backoff; attempts include the first call.
                retry_options=types.HttpRetryOptions(attempts=settings.llm_max_retries + 1),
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
        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,  # covers thinking and the reply together
            response_mime_type="application/json",
            response_json_schema=response_schema(output_type),
            thinking_config=thinking_config(model, effort),
        )
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=[types.Content(role="user", parts=[_part(block) for block in content])],
                config=config,
            )
        except genai_errors.APIError as exc:
            raise _api_error(exc) from exc
        except _NETWORK_ERRORS as exc:
            raise LLMError("Could not reach the Gemini API (network error or timeout).") from exc

        _raise_for_finish(response, max_tokens)
        try:
            parsed = output_type.model_validate_json(response.text or "")
        except pydantic.ValidationError as exc:
            raise LLMError(f"The model's reply could not be used ({type(exc).__name__}).") from exc

        usage = _usage(response.usage_metadata)
        reported = response.model_version or model
        usage.cost_usd = estimate_cost_usd(priced_model(reported, model), usage)
        return LLMResult(
            output=parsed,
            usage=usage,
            model=reported,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
