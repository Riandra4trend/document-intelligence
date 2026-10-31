"""Hybrid lexical + semantic retrieval with optional cross-encoder reranking."""

from docintel.retrieval.context import expand_context
from docintel.retrieval.models import Embedder, FastEmbedEmbedder, FastEmbedReranker, Reranker
from docintel.retrieval.retriever import Retriever, ScoredChunk, reciprocal_rank_fusion

__all__ = [
    "Embedder",
    "FastEmbedEmbedder",
    "FastEmbedReranker",
    "Reranker",
    "Retriever",
    "ScoredChunk",
    "expand_context",
    "reciprocal_rank_fusion",
]
