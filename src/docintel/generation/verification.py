"""Deterministic checks applied to every model answer before it reaches a user.

The model is asked to quote its evidence. This module verifies that each quote really occurs in the
source it cites, that every number in the answer appears in a cited source (or is the result of a
calculation that re-computes from cited operands), and reports anything it could not verify.
Nothing here calls a model, so the checks are cheap, repeatable and unit-tested.

Known limit, by design: a value copied from the right table but the wrong row or column passes,
because it does occur in the cited source. The cited row shown to the reader is the safeguard.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from docintel.generation.arithmetic import check_calculation
from docintel.generation.prompts import DraftAnswer
from docintel.models import AnswerStatus, Citation, RetrievedChunk
from docintel.text_utils import extract_numbers, fold_for_matching

_MARKER = re.compile(r"\[(S\d+)\]")
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
_FUZZY_THRESHOLD = 90.0


@dataclass(frozen=True)
class Verification:
    citations: list[Citation]
    warnings: list[str]
    grounded: bool  # a refusal, or verified evidence with every number accounted for


def quote_in_source(quote: str, source: str) -> bool:
    """True when ``quote`` occurs in ``source`` up to case, spacing, punctuation and table pipes.

    Every number in the quote must also be present in the source, so a fuzzy match can never pass
    a quote whose figures were changed.
    """
    folded_quote = fold_for_matching(quote).strip(" \"'“”.")
    folded_source = fold_for_matching(source)
    if not folded_quote:
        return False
    if not set(extract_numbers(folded_quote)) <= set(extract_numbers(folded_source)):
        return False
    if folded_quote in folded_source:
        return True
    fragments = [fragment for fragment in _ELLIPSIS.split(folded_quote) if fragment]
    return all(
        fuzz.partial_ratio(fragment, folded_source) >= _FUZZY_THRESHOLD for fragment in fragments
    )


def verify(draft: DraftAnswer, sources: Sequence[RetrievedChunk], question: str) -> Verification:
    by_id = {source.source_id: source for source in sources}
    warnings: list[str] = []
    citations = _resolve_citations(draft, by_id, warnings)

    evidence = " ".join(by_id[citation.source_id].chunk.search_text for citation in citations)
    allowed = set(extract_numbers(evidence)) | set(extract_numbers(question))
    calculation_ok = True
    if draft.calculation.strip():
        check = check_calculation(draft.calculation, allowed)
        calculation_ok = check.ok
        if check.ok:
            allowed |= set(check.results)
        else:
            warnings.append("Calculation could not be verified: " + "; ".join(check.problems) + ".")

    unsupported = _unsupported_numbers(draft.answer, allowed)
    if unsupported:
        warnings.append("Numbers not found in the cited pages: " + ", ".join(unsupported) + ".")

    if draft.status == AnswerStatus.NOT_FOUND.value:
        grounded = True
    else:
        if not citations:
            warnings.append("The answer has no citations; treat it as unverified.")
        verified_evidence = any(citation.verified for citation in citations)
        grounded = verified_evidence and not unsupported and calculation_ok
    return Verification(citations=citations, warnings=warnings, grounded=grounded)


def _resolve_citations(
    draft: DraftAnswer, by_id: dict[str, RetrievedChunk], warnings: list[str]
) -> list[Citation]:
    citations: list[Citation] = []
    for cited in draft.citations:
        source = by_id.get(cited.source_id)
        if source is None:
            warnings.append(f"Removed a citation to unknown source {cited.source_id}.")
            continue
        verified = quote_in_source(cited.quote, source.chunk.search_text)
        if not verified:
            warnings.append(
                f"The quote cited from page {source.chunk.page} ({cited.source_id}) was not found "
                "verbatim in that page's extracted text."
            )
        citations.append(_citation(source, cited.quote, verified))

    cited_ids = {citation.source_id for citation in citations}
    for marker in dict.fromkeys(_MARKER.findall(draft.answer)):
        if marker in cited_ids:
            continue
        if marker not in by_id:
            warnings.append(f"The answer refers to {marker}, which was not among the sources.")
            continue
        warnings.append(f"No supporting quote was given for {marker}.")
        citations.append(_citation(by_id[marker], "", verified=False))
        cited_ids.add(marker)
    return citations


def _unsupported_numbers(answer: str, allowed: set[str]) -> list[str]:
    unsupported: list[str] = []
    for number in extract_numbers(_MARKER.sub(" ", answer)):
        if number not in allowed and number not in unsupported:
            unsupported.append(number)
    return unsupported


def _citation(source: RetrievedChunk, quote: str, verified: bool) -> Citation:
    chunk = source.chunk
    return Citation(
        source_id=source.source_id,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        doc_title=chunk.doc_title,
        page=chunk.page,
        kind=chunk.kind,
        method=chunk.method,
        label=chunk.label,
        quote=quote,
        verified=verified,
        bbox=chunk.bbox,
    )
