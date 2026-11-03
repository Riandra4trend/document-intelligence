import numpy as np
import pytest

from docintel.config import RetrievalMode
from docintel.models import Chunk, ContentKind
from docintel.retrieval import (
    Reranker,
    Retriever,
    ScoredChunk,
    expand_context,
    reciprocal_rank_fusion,
)
from docintel.retrieval.bm25 import BM25Index, tokenize
from docintel.retrieval.context import is_errata
from tests.fakes import HashingEmbedder, ReverseReranker, make_chunk


def test_tokenize_canonicalises_numbers_codes_and_plurals() -> None:
    tokens = tokenize("TH-HDY trucks: 8,420 and 94.0% at facilities")
    assert "th-hdy" in tokens and "th" in tokens and "hdy" in tokens
    assert "truck" in tokens and "facility" in tokens
    assert "8420" in tokens and "94" in tokens


def test_bm25_prefers_documents_sharing_rare_terms() -> None:
    index = BM25Index(["cold chain storage tariff", "revenue grew strongly", "storage costs"])
    scores = index.scores("cold storage tariff")
    assert int(np.argmax(scores)) == 0
    assert scores[1] == 0


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
    assert [index for index, _ in fused] == [2, 1, 3]  # 2 is in both lists
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def _retriever(chunks: list[Chunk], reranker: Reranker | None = None) -> Retriever:
    embedder = HashingEmbedder()
    vectors = embedder.embed_passages([chunk.search_text for chunk in chunks])
    return Retriever(chunks, vectors=vectors, embedder=embedder, reranker=reranker)


@pytest.mark.parametrize("mode", [RetrievalMode.BM25, RetrievalMode.DENSE, RetrievalMode.HYBRID])
def test_each_mode_finds_the_matching_chunk(mode: RetrievalMode) -> None:
    chunks = [
        make_chunk("c1", "Revenue rose to THB 8,420 million"),
        make_chunk("c2", "The Cibitung cold store ran at 96% utilisation"),
        make_chunk("c3", "Women held 38% of management positions"),
    ]
    hits = _retriever(chunks).search("Cibitung cold store utilisation", mode=mode, top_k=2)
    assert hits[0].chunk.chunk_id == "c2"


def test_rerank_reorders_fused_candidates() -> None:
    chunks = [make_chunk("short", "store"), make_chunk("long", "store " + "padding " * 20)]
    hits = _retriever(chunks, ReverseReranker()).search(
        "store", mode=RetrievalMode.HYBRID_RERANK, top_k=2
    )
    assert [hit.chunk.chunk_id for hit in hits] == ["long", "short"]


def test_full_mode_returns_every_allowed_chunk_in_reading_order() -> None:
    chunks = [
        make_chunk("a1", "alpha", doc_id="doc-a"),
        make_chunk("b1", "beta", doc_id="doc-b"),
        make_chunk("a2", "gamma", doc_id="doc-a"),
    ]
    hits = _retriever(chunks).search(
        "anything", mode=RetrievalMode.FULL, top_k=1, doc_ids={"doc-a"}
    )
    assert [hit.chunk.chunk_id for hit in hits] == ["a1", "a2"]


def test_document_quota_keeps_every_relevant_document_in_play() -> None:
    # doc-b's passage ranks 5th: outside the top 3, but within 2 x top-k, so clearly relevant.
    chunks = [make_chunk(f"a{i}", f"revenue revenue revenue {i}", doc_id="doc-a") for i in range(4)]
    chunks.append(make_chunk("b0", "revenue", doc_id="doc-b"))
    hits = _retriever(chunks).search("revenue", mode=RetrievalMode.BM25, top_k=3)
    assert {hit.chunk.doc_id for hit in hits} == {"doc-a", "doc-b"}


def test_document_quota_leaves_the_main_report_most_of_the_context() -> None:
    chunks = [make_chunk(f"a{i}", f"cibitung utilisation {i}", doc_id="doc-a") for i in range(8)]
    chunks += [
        make_chunk(f"{d}{i}", f"cibitung notes {i}", doc_id=d) for d in ("b", "c") for i in range(2)
    ]
    hits = _retriever(chunks).search("cibitung utilisation", mode=RetrievalMode.BM25, top_k=6)
    documents = [hit.chunk.doc_id for hit in hits]
    assert documents.count("doc-a") >= 4  # the report the question is about keeps the majority
    assert len(set(documents)) == 3


def test_expand_context_pins_errata_and_completes_tables() -> None:
    corpus = [
        make_chunk("p1", "Our electric fleet grew to 218.", page=9, section="Fleet"),
        make_chunk(
            "t1",
            "| Vehicle | Total |",
            page=9,
            section="Fleet",
            kind=ContentKind.TABLE,
            label="Table 3. Fleet",
        ),
        make_chunk(
            "t2a", "| Code | Util |", page=7, kind=ContentKind.TABLE, label="Table 2. Sites"
        ),
        make_chunk(
            "t2b",
            "| ID-CBT | 96% |",
            page=8,
            kind=ContentKind.TABLE,
            label="Table 2. Sites (continued)",
        ),
        make_chunk("e1", "The correct figure is 82.", page=12, section="Appendix A > Errata"),
        make_chunk(
            "g1", "OTD: on-time delivery.", page=12, section="Appendix A: Glossary and errata"
        ),
    ]
    hits = [ScoredChunk(corpus[0], 1.0), ScoredChunk(corpus[3], 0.9)]
    expanded = [hit.chunk.chunk_id for hit in expand_context(hits, corpus)]
    assert expanded[:2] == ["p1", "t2b"]
    assert {"e1", "t2a", "t1"} <= set(expanded)  # errata, table sibling, table beside the prose
    assert "g1" not in expanded  # a glossary whose title merely mentions errata is not pinned


@pytest.mark.parametrize(
    ("section", "pinned"),
    [
        ("Appendix A: Glossary and errata > Errata", True),
        ("Appendix C: Errata and restatements", True),
        ("4. Corrections", True),
        ("Glossary and errata", False),
        ("Appendix A: Glossary and errata", False),
        ("Corrective actions after the June incident", False),
    ],
)
def test_errata_are_recognised_by_their_own_heading(section: str, pinned: bool) -> None:
    assert is_errata(make_chunk("c", "text", section=section)) is pinned


def test_expand_context_respects_the_token_budget() -> None:
    corpus = [
        make_chunk("hit", "short prose", page=1),
        make_chunk("big", "| x |\n" * 2_000, page=1, kind=ContentKind.TABLE, label="Table 9. Big"),
    ]
    expanded = expand_context([ScoredChunk(corpus[0], 1.0)], corpus, max_extra_tokens=100)
    assert [hit.chunk.chunk_id for hit in expanded] == ["hit"]
