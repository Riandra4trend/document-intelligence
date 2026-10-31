"""Runtime configuration from environment variables (prefix ``DOCINTEL_``) and an optional ``.env``."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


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

    # Models. Thinking is always on for these models; effort is the depth/cost control.
    answer_model: str = "claude-opus-5-5"
    answer_effort: Effort = "medium"
    vision_model: str = "claude-opus-5-5"
    vision_effort: Effort = "medium"
    judge_model: str = "claude-opus-5-5"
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

    @property
    def has_llm_credentials(self) -> bool:
        key = self.anthropic_api_key
        has_key = key is not None and bool(key.get_secret_value().strip())
        return has_key or bool(os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip())

    def resolve_profile(self, requested: IngestionProfile | None = None) -> IngestionProfile:
        profile = requested or self.ingestion_profile
        if profile is not IngestionProfile.AUTO:
            return profile
        return IngestionProfile.VISION if self.has_llm_credentials else IngestionProfile.OCR
