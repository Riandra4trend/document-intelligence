"""Local embedding and cross-encoder models (ONNX via fastembed: no GPU, no API key, no per-query cost)."""

from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# Retrieval instructions recommended by the model authors for the query side.
_QUERY_PREFIXES = {
    "BAAI/bge-": "Represent this sentence for searching relevant passages: ",
    "snowflake/snowflake-arctic-embed": "Represent this sentence for searching relevant passages: ",
    "nomic-ai/nomic-embed-text": "search_query: ",
}
_PASSAGE_PREFIXES = {"nomic-ai/nomic-embed-text": "search_document: "}


def _use_https_if_xet_blocked() -> None:
    """Model downloads use Hugging Face's ``hf_xet`` extension when it is installed. It is a native
    DLL that locked-down Windows machines (Smart App Control) can block, which makes every download
    fail. If it cannot load, switch to plain HTTPS downloads. Must run before huggingface_hub imports.
    """
    if os.environ.get("HF_HUB_DISABLE_XET"):
        return
    try:
        importlib.import_module("hf_xet")
    except ImportError:
        os.environ["HF_HUB_DISABLE_XET"] = "1"


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.name = model_name
        self._cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        prefix = _prefix_for(self.name, _PASSAGE_PREFIXES)
        return _normalize(np.array(list(self._load().embed([prefix + text for text in texts]))))

    def embed_query(self, text: str) -> np.ndarray:
        prefix = _prefix_for(self.name, _QUERY_PREFIXES)
        vectors = _normalize(np.array(list(self._load().embed([prefix + text]))))
        query_vector: np.ndarray = vectors[0]
        return query_vector

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                _use_https_if_xet_blocked()
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.name, cache_dir=str(self._cache_dir))
            return self._model


class FastEmbedReranker:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.name = model_name
        self._cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.Lock()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(score) for score in self._load().rerank(query, list(passages))]

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                _use_https_if_xet_blocked()
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(self.name, cache_dir=str(self._cache_dir))
            return self._model


def _prefix_for(model_name: str, prefixes: dict[str, str]) -> str:
    return next((value for key, value in prefixes.items() if model_name.startswith(key)), "")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized: np.ndarray = vectors / np.clip(norms, 1e-12, None)
    return normalized
