"""Deterministic fakes for the model seams, so tests never touch the network or download models."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from docintel.config import Effort
from docintel.llm import ContentBlock, LLMResult
from docintel.models import BBox, Chunk, ContentKind, ExtractionMethod, TokenUsage

REPORT_PDF = Path(__file__).parents[1] / "data" / "Kirana_Logistics_Annual_Report_2025.pdf"


class FakeLLM:
    """Returns scripted structured outputs per output type and records every request."""

    def __init__(self, responders: dict[type[BaseModel], Callable[[str], BaseModel]]) -> None:
        self._responders = responders
        self.calls: list[tuple[type[BaseModel], str]] = []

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
        text = "\n".join(block.get("text", "") for block in content)
        self.calls.append((output_type, text))
        output = self._responders[output_type](text)
        usage = TokenUsage(input_tokens=100, output_tokens=20, cost_usd=0.001)
        return LLMResult(output=output, usage=usage, model="fake-model", latency_ms=1.0)


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size vector: deterministic and good enough to rank
    passages that share words with the query."""

    name = "hashing-test-embedder"

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimensions, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self._dimensions] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


class ReverseReranker:
    """Scores passages by length so tests can see that reranking reorders candidates."""

    name = "length-test-reranker"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(len(passage)) for passage in passages]


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    page: int = 1,
    doc_id: str = "doc-a",
    kind: ContentKind = ContentKind.PROSE,
    section: str | None = "Section",
    label: str | None = None,
    method: ExtractionMethod = ExtractionMethod.TEXT_LAYER,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=f"Title of {doc_id}",
        page=page,
        kind=kind,
        method=method,
        section=section,
        label=label,
        text=text,
        bbox=BBox(x0=10, y0=10, x1=100, y1=50),
        element_ids=[f"{chunk_id}-e"],
    )
