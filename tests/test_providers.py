"""Choosing between Claude and Gemini: default models, keys, and routing each request by model id."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from docintel.config import Effort, IngestionProfile, Settings, provider_for
from docintel.errors import ConfigurationError
from docintel.llm import ContentBlock, LLMResult, RoutingLLM, text_block
from docintel.models import TokenUsage


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_model_ids_name_their_provider() -> None:
    assert provider_for("gemini-4-argon") == "gemini"
    assert provider_for("models/gemini-3.8-flash") == "gemini"
    assert provider_for("claude-opus-5-5") == "anthropic"


def test_only_a_gemini_key_selects_gemini_models(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, GEMINI_API_KEY="g-key")
    assert settings.provider == "gemini"
    assert {settings.answer_model, settings.vision_model, settings.judge_model} == {
        "gemini-4-argon"
    }
    assert settings.has_llm_credentials
    assert settings.resolve_profile() is IngestionProfile.VISION


def test_google_api_key_is_accepted_too(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _settings(monkeypatch, GOOGLE_API_KEY="g-key").provider == "gemini"


def test_claude_stays_the_default_when_both_keys_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(monkeypatch, ANTHROPIC_API_KEY="a-key", GEMINI_API_KEY="g-key")
    assert settings.provider == "anthropic"
    assert settings.answer_model == "claude-opus-5-5"


def test_provider_and_model_can_be_chosen_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(
        monkeypatch,
        ANTHROPIC_API_KEY="a-key",
        GEMINI_API_KEY="g-key",
        DOCINTEL_LLM_PROVIDER="gemini",
        DOCINTEL_VISION_MODEL="gemini-3.8-flash",
    )
    assert (settings.answer_model, settings.vision_model) == ("gemini-4-argon", "gemini-3.8-flash")


def test_missing_keys_name_what_each_configured_model_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        monkeypatch, GEMINI_API_KEY="g-key", DOCINTEL_ANSWER_MODEL="claude-opus-5-5"
    )
    assert settings.vision_model == "gemini-4-argon"
    assert settings.missing_keys() == ["ANTHROPIC_API_KEY"]
    assert not settings.has_llm_credentials


class _Recorder:
    def __init__(self, name: str) -> None:
        self.name = name
        self.models: list[str] = []

    def structured(
        self,
        *,
        system: str,
        content: Sequence[ContentBlock],
        output_type: type[Any],
        model: str,
        effort: Effort,
        max_tokens: int = 16_000,
    ) -> LLMResult[Any]:
        self.models.append(model)
        return LLMResult(output=output_type(), usage=TokenUsage(), model=self.name, latency_ms=0)


class _Empty(BaseModel):
    pass


def test_router_sends_each_request_to_its_models_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claude, gemini = _Recorder("claude"), _Recorder("gemini")
    router = RoutingLLM(_settings(monkeypatch), {"anthropic": claude, "gemini": gemini})
    for model in ("gemini-4-argon", "claude-opus-5-5", "gemini-3.8-flash"):
        router.structured(
            system="s", content=[text_block("q")], output_type=_Empty, model=model, effort="low"
        )
    assert claude.models == ["claude-opus-5-5"]
    assert gemini.models == ["gemini-4-argon", "gemini-3.8-flash"]


def test_router_reports_the_key_a_model_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    router = RoutingLLM(_settings(monkeypatch, ANTHROPIC_API_KEY="a-key"))
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        router.structured(
            system="s", content=[], output_type=_Empty, model="gemini-4-argon", effort="low"
        )
