"""Hybrid retrieval: BM25 + dense candidates fused with Reciprocal Rank Fusion, then re-scored by a
cross-encoder. Each stage can be switched off (``RetrievalMode``) so its contribution is measurable."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

from docintel.config import RetrievalMode
from docintel.models import Chunk
from docintel.retrieval.bm25 import BM25Index
from docintel.retrieval.models import Embedder, Reranker

_PER_DOCUMENT_QUOTA = 2


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # scale depends on the mode: BM25, cosine, RRF or cross-encoder logit


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse rankings by summing 1 / (k + rank). Rank-based, so BM25 and cosine scales never mix."""
    fused: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        vectors: np.ndarray | None,
        embedder: Embedder | None,
        reranker: Reranker | None,
        rrf_k: int = 60,
    ) -> None:
        if vectors is not None and vectors.shape[0] != len(chunks):
            raise ValueError("One embedding row is required per chunk.")
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder
        self._reranker = reranker
        self._rrf_k = rrf_k
        self._bm25 = BM25Index([chunk.search_text for chunk in self._chunks])

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self._chunks

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        top_k: int,
        candidate_k: int = 30,
        doc_ids: Collection[str] | None = None,
    ) -> list[ScoredChunk]:
        allowed = np.array(
            [doc_ids is None or chunk.doc_id in doc_ids for chunk in self._chunks], dtype=bool
        )
        if not allowed.any():
            return []
        if mode is RetrievalMode.FULL:
            return [
                ScoredChunk(chunk, 0.0)
                for chunk, ok in zip(self._chunks, allowed, strict=True)
                if ok
            ]
        ranked = self._rank(query, mode, allowed, depth=max(candidate_k, top_k))
        return [
            ScoredChunk(self._chunks[index], score)
            for index, score in self._with_document_quota(ranked, top_k)
        ]

    def _rank(
        self, query: str, mode: RetrievalMode, allowed: np.ndarray, depth: int
    ) -> list[tuple[int, float]]:
        if mode is RetrievalMode.BM25:
            scores = self._bm25.scores(query)
            ranking = self._ranking(scores, allowed, depth, drop_zero=True)
            return [(index, float(scores[index])) for index in ranking]
        if mode is RetrievalMode.DENSE:
            scores = self._dense_scores(query)
            return [
                (index, float(scores[index])) for index in self._ranking(scores, allowed, depth)
            ]
        lexical = self._ranking(self._bm25.scores(query), allowed, depth, drop_zero=True)
        semantic = self._ranking(self._dense_scores(query), allowed, depth)
        fused = reciprocal_rank_fusion([lexical, semantic], k=self._rrf_k)[:depth]
        if mode is RetrievalMode.HYBRID:
            return fused
        return self._rerank(query, [index for index, _ in fused])

    def _with_document_quota(
        self, ranked: Sequence[tuple[int, float]], top_k: int
    ) -> list[tuple[int, float]]:
        """With several documents in scope, reserve each document's best passages so a comparison
        across reports always sees every report; otherwise plain top-k."""
        documents = list(dict.fromkeys(self._chunks[index].doc_id for index, _ in ranked))
        if len(documents) < 2:
            return list(ranked[:top_k])
        reserved = [
            item
            for document in documents
            for item in [x for x in ranked if self._chunks[x[0]].doc_id == document][
                :_PER_DOCUMENT_QUOTA
            ]
        ][:top_k]
        rest = [item for item in ranked if item not in reserved][: top_k - len(reserved)]
        position = {index: rank for rank, (index, _) in enumerate(ranked)}
        return sorted(reserved + rest, key=lambda item: position[item[0]])

    def _dense_scores(self, query: str) -> np.ndarray:
        if self._vectors is None or self._embedder is None:
            raise RuntimeError("Dense retrieval needs an embedder and chunk vectors.")
        scores: np.ndarray = self._vectors @ self._embedder.embed_query(query)
        return scores

    def _rerank(self, query: str, candidates: Sequence[int]) -> list[tuple[int, float]]:
        if self._reranker is None:
            raise RuntimeError("Reranking needs a cross-encoder.")
        passages = [self._chunks[index].search_text for index in candidates]
        scores = self._reranker.score(query, passages)
        return sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])

    @staticmethod
    def _ranking(
        scores: np.ndarray, allowed: np.ndarray, limit: int, *, drop_zero: bool = False
    ) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        ranking = [int(index) for index in order if allowed[index]]
        if drop_zero:
            ranking = [index for index in ranking if scores[index] > 0]
        return ranking[:limit]
