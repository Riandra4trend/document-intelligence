"""Runtime configuration from environment variables (prefix ``DOCINTEL_``) and an optional ``.env``."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]
Provider = Literal["anthropic", "gemini"]

# The model used for answering, vision and judging when none is configured.
DEFAULT_MODELS: dict[Provider, str] = {
    "anthropic": "claude-opus-5-5",
    "gemini": "gemini-4-argon",
}
API_KEY_ENV: dict[Provider, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def provider_for(model: str) -> Provider:
    """The provider that serves a model id: Gemini ids start with "gemini", the rest are Claude."""
    return "gemini" if model.lower().removeprefix("models/").startswith("gemini") else "anthropic"


class IngestionProfile(StrEnum):
    """How visual content is extracted. Each profile is a superset of the previous one."""

    TEXT = "text"  # native text layer and tables only
    OCR = "ocr"  # + local OCR of images and scanned pages
    VISION = (
        "vision"  # + vision-model transcription of images and scanned pages (OCR cross-checks it)
    )
    AUTO = "auto"  # VISION when model credentials are configured, otherwise OCR


class RetrievalMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"  # BM25 + dense, fused with reciprocal rank fusion
    HYBRID_RERANK = "hybrid_rerank"  # hybrid candidates re-scored by a cross-encoder
    FULL = "full"  # no retrieval: every chunk in reading order (baseline for what retrieval loses)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCINTEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # a copied .env.example ("ANTHROPIC_API_KEY=") means "no key"
        extra="ignore",
    )

    home: Path = Path(".docintel")
    # Local embedding/reranker models. Kept short and shared: the Hugging Face cache layout nests deep
    # folders, which can exceed the Windows 260-character path limit under a long project path.
    models_dir: Path = Path.home() / ".cache" / "docintel" / "models"
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    # Whose models are the defaults below. Unset: the provider that has a key (Anthropic if both do).
    llm_provider: Provider | None = None

    # Models; empty means the provider's default (DEFAULT_MODELS). Each model is sent to the provider
    # its id belongs to, so providers can be mixed (e.g. Gemini for vision, Claude for answers).
    # Thinking is always on for these models; effort is the depth/cost control.
    answer_model: str = ""
    answer_effort: Effort = "medium"
    vision_model: str = ""
    vision_effort: Effort = "medium"
    judge_model: str = ""
    judge_effort: Effort = "medium"
    llm_timeout_s: float = (
        120.0  # per attempt; timeouts are retried, so keep the worst case bounded
    )
    llm_max_retries: int = 2

    # Ingestion
    ingestion_profile: IngestionProfile = IngestionProfile.AUTO
    render_dpi: int = 200
    vision_workers: int = 4

    # Chunking and retrieval
    chunk_target_tokens: int = 350
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # Hybrid by default: in our evaluation the cross-encoder added ~1.5 s per question on CPU without
    # improving what reaches the model (Hit@6); see eval/results/report.md.
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    candidate_k: int = 20
    top_k: int = 6
    rrf_k: int = 60

    @model_validator(mode="after")
    def _default_models(self) -> Self:
        default = DEFAULT_MODELS[self.provider]
        self.answer_model = self.answer_model or default
        self.vision_model = self.vision_model or default
        self.judge_model = self.judge_model or default
        return self

    @property
    def provider(self) -> Provider:
        if self.llm_provider is not None:
            return self.llm_provider
        if self.has_key("gemini") and not self.has_key("anthropic"):
            return "gemini"
        return "anthropic"

    def has_key(self, provider: Provider) -> bool:
        if provider == "gemini":
            return _is_set(self.gemini_api_key)
        return _is_set(self.anthropic_api_key) or bool(
            os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
        )

    def missing_keys(self) -> list[str]:
        """Environment variables still needed by the answer and vision models."""
        providers = sorted({provider_for(self.answer_model), provider_for(self.vision_model)})
        return [API_KEY_ENV[provider] for provider in providers if not self.has_key(provider)]

    @property
    def has_llm_credentials(self) -> bool:
        return not self.missing_keys()

    def resolve_profile(self, requested: IngestionProfile | None = None) -> IngestionProfile:
        profile = requested or self.ingestion_profile
        if profile is not IngestionProfile.AUTO:
            return profile
        return IngestionProfile.VISION if self.has_llm_credentials else IngestionProfile.OCR


def _is_set(key: SecretStr | None) -> bool:
    return key is not None and bool(key.get_secret_value().strip())
