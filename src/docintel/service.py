"""Application service: the single composition root used by the CLI, the API and the evaluation."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pymupdf

from docintel.chunking import build_chunks
from docintel.config import IngestionProfile, RetrievalMode, Settings
from docintel.errors import ConfigurationError, DocumentNotFoundError, InvalidRequestError
from docintel.generation import Answerer
from docintel.ingestion import IngestionPipeline
from docintel.ingestion.transcription import (
    OcrReader,
    OcrTranscriber,
    Transcriber,
    VisionTranscriber,
)
from docintel.llm import LLMClient, RoutingLLM
from docintel.models import Answer, Chunk, ConversationTurn, DocumentRecord, RetrievedChunk
from docintel.retrieval import (
    Embedder,
    FastEmbedEmbedder,
    FastEmbedReranker,
    Reranker,
    Retriever,
    ScoredChunk,
    expand_context,
)
from docintel.store import DocumentStore

logger = logging.getLogger(__name__)

PAGE_RENDER_DPI = 110  # also injected into the web UI, which maps citation boxes onto the image


class DocIntel:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        store: DocumentStore | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or DocumentStore(settings.home)
        self._llm = llm
        self._embedder = embedder or FastEmbedEmbedder(
            settings.embedding_model, settings.models_dir
        )
        self._reranker = reranker or FastEmbedReranker(settings.reranker_model, settings.models_dir)
        self._retriever: Retriever | None = None
        self._lock = threading.Lock()

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            missing = self.settings.missing_keys()
            if missing:
                none_set = not any(self.settings.has_key(p) for p in ("anthropic", "gemini"))
                needed = (
                    "ANTHROPIC_API_KEY or GEMINI_API_KEY" if none_set else " and ".join(missing)
                )
                raise ConfigurationError(
                    f"No API key for the configured models. Set {needed} in .env (see .env.example)."
                )
            self._llm = RoutingLLM(self.settings)
        return self._llm

    def with_home(self, home: Path) -> DocIntel:
        """A service over a separate index that shares this one's models and credentials."""
        return DocIntel(
            self.settings.model_copy(update={"home": home}),
            llm=self._llm,
            embedder=self._embedder,
            reranker=self._reranker,
        )

    # Ingestion ---------------------------------------------------------------------------------

    def ingest(self, pdf: Path, *, profile: IngestionProfile | None = None) -> DocumentRecord:
        resolved = self.settings.resolve_profile(profile)
        transcriber, fallback = self._transcribers(resolved)
        pipeline = IngestionPipeline(
            profile_name=resolved.value,
            transcriber=transcriber,
            fallback=fallback,
            render_dpi=self.settings.render_dpi,
            workers=self.settings.vision_workers,
        )
        document = pipeline.run(pdf)
        chunks = build_chunks(
            document.elements,
            doc_title=document.record.title,
            target_tokens=self.settings.chunk_target_tokens,
        )
        with self._lock:
            for existing in self.store.documents():  # the same file under another name
                if existing.sha256 == document.record.sha256:
                    self.store.delete(existing.doc_id)
            self.store.save(document.record, document.elements, chunks, pdf)
            self._retriever = None
        return document.record

    def delete(self, doc_id: str) -> None:
        with self._lock:
            self.store.delete(doc_id)
            self._retriever = None

    def _transcribers(
        self, profile: IngestionProfile
    ) -> tuple[Transcriber | None, Transcriber | None]:
        if profile is IngestionProfile.TEXT:
            return None, None
        reader = OcrReader()
        if profile is IngestionProfile.OCR:
            return OcrTranscriber(reader), None
        vision = VisionTranscriber(
            self.llm,
            model=self.settings.vision_model,
            effort=self.settings.vision_effort,
            cache_dir=self.store.vision_cache_dir,
            ocr=reader,
        )
        return vision, OcrTranscriber(reader)

    # Retrieval and answering -------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode | None = None,
        top_k: int | None = None,
        doc_ids: Collection[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Ranked chunks only: what retrieval quality is measured on."""
        retriever = self._retriever_for(doc_ids)
        hits = retriever.search(
            query,
            mode=mode or self.settings.retrieval_mode,
            top_k=top_k or self.settings.top_k,
            candidate_k=self.settings.candidate_k,
            doc_ids=doc_ids,
        )
        return _numbered(hits)

    def context(
        self,
        query: str,
        *,
        mode: RetrievalMode | None = None,
        doc_ids: Collection[str] | None = None,
    ) -> list[RetrievedChunk]:
        """What the model sees: ranked chunks plus sibling table segments and pinned errata."""
        retriever = self._retriever_for(doc_ids)
        hits = retriever.search(
            query,
            mode=mode or self.settings.retrieval_mode,
            top_k=self.settings.top_k,
            candidate_k=self.settings.candidate_k,
            doc_ids=doc_ids,
        )
        return _numbered(expand_context(hits, retriever.chunks))

    def ask(
        self,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
        doc_ids: Collection[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        answerer = Answerer(
            self.llm, model=self.settings.answer_model, effort=self.settings.answer_effort
        )
        mode = mode or self.settings.retrieval_mode
        started = time.perf_counter()
        search_query, condense_usage = answerer.standalone_question(question, history)
        condensed = time.perf_counter()
        sources = self.context(search_query, mode=mode, doc_ids=doc_ids)
        retrieved = time.perf_counter()
        answer = answerer.answer(
            question=question,
            search_query=search_query,
            sources=sources,
            cache_sources=mode is RetrievalMode.FULL,
        )
        finished = time.perf_counter()
        timings = {
            "condense": (condensed - started) * 1000,
            "retrieve": (retrieved - condensed) * 1000,
            "generate": (finished - retrieved) * 1000,
            "total": (finished - started) * 1000,
        }
        answer = answer.model_copy(
            update={"usage": answer.usage + condense_usage, "timings_ms": timings}
        )
        self.store.append_audit(answer, mode=mode.value)
        return answer

    def _retriever_for(self, doc_ids: Collection[str] | None) -> Retriever:
        """The retriever, after checking the scope: an empty index or an unknown document is a usage
        error to report, not a question the documents "cannot answer"."""
        retriever = self.retriever()
        indexed = {chunk.doc_id for chunk in retriever.chunks}
        if not indexed:
            raise ConfigurationError("No documents ingested yet: run `docintel ingest <file.pdf>`.")
        unknown = sorted(set(doc_ids or ()) - indexed)
        if unknown:
            raise DocumentNotFoundError(
                f"No document with id {', '.join(unknown)} (see `docintel docs`)."
            )
        return retriever

    def retriever(self) -> Retriever:
        with self._lock:
            if self._retriever is None:
                chunks = self.store.chunks()
                self._retriever = Retriever(
                    chunks,
                    vectors=self._vectors(chunks),
                    embedder=self._embedder,
                    reranker=self._reranker,
                    rrf_k=self.settings.rrf_k,
                )
            return self._retriever

    def _vectors(self, chunks: Sequence[Chunk]) -> np.ndarray | None:
        """Embeddings for all chunks, computed once per document and model, then cached on disk."""
        if not chunks:
            return None
        parts: list[np.ndarray] = []
        for doc_id in dict.fromkeys(chunk.doc_id for chunk in chunks):
            texts = [chunk.search_text for chunk in chunks if chunk.doc_id == doc_id]
            vectors = self.store.load_embeddings(doc_id, self._embedder.name, len(texts))
            if vectors is None:
                logger.info("Embedding %d chunks of %s", len(texts), doc_id)
                vectors = self._embedder.embed_passages(texts)
                self.store.save_embeddings(doc_id, self._embedder.name, vectors)
            parts.append(vectors)
        return np.vstack(parts)

    # Documents ---------------------------------------------------------------------------------

    def documents(self) -> list[DocumentRecord]:
        return self.store.documents()

    def page_png(self, doc_id: str, page: int) -> bytes:
        with pymupdf.open(self.store.pdf_path(doc_id)) as doc:
            if not 1 <= page <= doc.page_count:
                raise InvalidRequestError(f"Page {page} is out of range (1-{doc.page_count}).")
            pixmap = doc[page - 1].get_pixmap(dpi=PAGE_RENDER_DPI, alpha=False)
            png: bytes = pixmap.tobytes("png")
            return png


def _numbered(hits: Sequence[ScoredChunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(source_id=f"S{rank}", rank=rank, score=hit.score, chunk=hit.chunk)
        for rank, hit in enumerate(hits, start=1)
    ]
