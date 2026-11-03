"""Context assembly: what the model sees beyond the top-ranked chunks.

Three cheap, deterministic additions for things ranking alone gets wrong, in priority order:

1. Errata. Corrections of the documents in play are always included, so a corrected figure is never
   quoted just because the correction did not rank for the question.
2. Table siblings. When one segment of a table is retrieved, the other segments come along (a table
   that continues across pages, or was split by rows), so "which sites are above 92%?" sees every row.
3. Tables beside retrieved prose. Prose that discusses a topic ("our electric fleet grew ...") usually
   sits next to the table holding its numbers (Table 3, fleet by country).

Additions share a token budget so the context stays small and predictable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from docintel.models import Chunk, ContentKind
from docintel.retrieval.retriever import ScoredChunk
from docintel.text_utils import approx_tokens

# A section counts as errata when its own heading leads with an errata word, after any numbering
# such as "Appendix C:" or "4.2": "Errata", "Appendix C: Errata and restatements", "4. Corrections".
# "Glossary and errata" is mostly glossary, so that one is left to ranking.
_HEADING_NUMBERING = re.compile(
    r"^(?:(?:appendix|annex|schedule|section|part|note)\s+[\w.]+|\d+(?:\.\d+)*)\s*[:.\-]?\s*",
    re.IGNORECASE,
)
_ERRATA_HEADING = re.compile(
    r"(errata|erratum|corrigend(um|a)|corrections?|restatements?)\b", re.IGNORECASE
)
_CONTINUED = " (continued)"
_ERRATA_FROM_TOP = 3  # pin errata of the reports behind the best hits, not of every report


def expand_context(
    hits: Sequence[ScoredChunk], corpus: Sequence[Chunk], *, max_extra_tokens: int = 1_500
) -> list[ScoredChunk]:
    documents = {hit.chunk.doc_id for hit in hits[:_ERRATA_FROM_TOP]}  # the reports in question
    retrieved = [hit.chunk for hit in hits]
    additions: Iterable[Chunk] = (
        *(chunk for chunk in corpus if chunk.doc_id in documents and is_errata(chunk)),
        *(chunk for hit in retrieved for chunk in corpus if _same_table(chunk, hit)),
        *(chunk for hit in retrieved for chunk in corpus if _table_beside(chunk, hit)),
    )
    selected = list(hits)
    included = {chunk.chunk_id for chunk in retrieved}
    budget = max_extra_tokens
    for chunk in additions:
        cost = approx_tokens(chunk.text)
        if chunk.chunk_id not in included and cost <= budget:
            selected.append(ScoredChunk(chunk, 0.0))
            included.add(chunk.chunk_id)
            budget -= cost
    return selected


def is_errata(chunk: Chunk) -> bool:
    heading = (chunk.section or "").split(" > ")[-1].strip()
    return bool(_ERRATA_HEADING.match(_HEADING_NUMBERING.sub("", heading)))


def table_group(chunk: Chunk) -> str | None:
    if chunk.kind is not ContentKind.TABLE or not chunk.label:
        return None
    return chunk.label.removesuffix(_CONTINUED)


def _same_table(candidate: Chunk, hit: Chunk) -> bool:
    group = table_group(hit)
    return group is not None and candidate.doc_id == hit.doc_id and table_group(candidate) == group


def _table_beside(candidate: Chunk, hit: Chunk) -> bool:
    return (
        hit.kind is ContentKind.PROSE
        and candidate.kind is ContentKind.TABLE
        and (candidate.doc_id, candidate.page, candidate.section)
        == (hit.doc_id, hit.page, hit.section)
    )
