"""Deterministic checks applied to every model answer before it reaches a user.

The model is asked to quote its evidence. This module checks that:

* every quote occurs in the source it cites (exactly, once case, spacing, punctuation and table pipes
  are ignored - so a changed figure, a dropped "not" or a row stitched from two rows fails);
* every number in the answer occurs in the cited sources' own words (not in generated headers such as
  page numbers), or is the result of a calculation that re-computes from cited operands;
* no number in the answer is one the vision model read from an image but OCR could not confirm.

An answer is ``grounded`` only if all of that holds for *every* citation. Nothing here calls a model,
so the checks are cheap, repeatable and unit-tested.

Known limit, by design: a value copied from the right table but the wrong row or column passes,
because it does occur in the cited source. The cited row shown to the reader is the safeguard.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from docintel.generation.arithmetic import check_calculation
from docintel.generation.prompts import DraftAnswer
from docintel.models import AnswerStatus, Chunk, Citation, RetrievedChunk
from docintel.text_utils import extract_numbers, fold_for_matching

_MARKER = re.compile(r"\[(S\d+)\]")
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
_NOT_WORD = re.compile(r"[^\w.]+")
_STRAY_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")  # keep only decimal points
_PAGE_REFERENCE = re.compile(r"\b(?:pages?|pp?\.)\s*\d{1,4}\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass(frozen=True)
class Verification:
    citations: list[Citation]
    warnings: list[str]
    grounded: bool  # every citation verified, every number accounted for


def quote_in_source(quote: str, source: str) -> bool:
    """True when every part of ``quote`` (split at ellipses) occurs in ``source``, ignoring case,
    accents, spacing, punctuation and table pipes. Words that OCR glued together still match."""
    squashed_source = _squash(source)
    fragments = [squashed for part in _ELLIPSIS.split(quote) if (squashed := _squash(part))]
    return bool(fragments) and all(fragment in squashed_source for fragment in fragments)


def verify(draft: DraftAnswer, sources: Sequence[RetrievedChunk], question: str) -> Verification:
    by_id = {source.source_id: source for source in sources}
    warnings: list[str] = []
    citations, unknown_ids = _resolve_citations(draft, by_id, warnings)
    cited_chunks = [by_id[citation.source_id].chunk for citation in citations]
    evidence = "\n".join(chunk.evidence_text for chunk in cited_chunks)

    refusal = draft.status == AnswerStatus.NOT_FOUND.value
    allowed = set(extract_numbers(evidence, loose=True)) | set(_YEAR.findall(question))
    if refusal:
        allowed |= set(extract_numbers(question))  # a refusal may restate the premise it rejects

    calculation_ok, calculated = True, []
    if draft.calculation.strip():
        check = check_calculation(draft.calculation, allowed, evidence)
        calculation_ok = check.ok
        if check.ok:
            allowed |= {result.lstrip("-") for result in check.results}
            calculated = check.values
        else:
            warnings.append("Calculation could not be verified: " + "; ".join(check.problems) + ".")

    unsupported = _unsupported_numbers(draft.answer, allowed, calculated)
    if unsupported:
        echoed = set(extract_numbers(question))
        notes = [f"{n} (only in the question)" if n in echoed else n for n in unsupported]
        warnings.append("Numbers not found in the cited pages: " + ", ".join(notes) + ".")
    unconfirmed = _unconfirmed_numbers(draft.answer, cited_chunks)
    if unconfirmed:
        warnings.append(
            "Read from an image and not confirmed by OCR: "
            + ", ".join(unconfirmed)
            + "; check the cited page."
        )
    if not refusal and not citations:
        warnings.append("The answer has no citations; treat it as unverified.")

    grounded = (
        all(citation.verified for citation in citations)
        and not unknown_ids
        and not unsupported
        and not unconfirmed
        and calculation_ok
        and (refusal or bool(citations))
    )
    return Verification(citations=citations, warnings=warnings, grounded=grounded)


def _squash(text: str) -> str:
    return _STRAY_DOT.sub("", _NOT_WORD.sub("", fold_for_matching(text)))


def _resolve_citations(
    draft: DraftAnswer, by_id: dict[str, RetrievedChunk], warnings: list[str]
) -> tuple[list[Citation], list[str]]:
    citations: list[Citation] = []
    unknown: list[str] = []
    for cited in draft.citations:
        source = by_id.get(cited.source_id)
        if source is None:
            unknown.append(cited.source_id)
            warnings.append(f"Removed a citation to unknown source {cited.source_id}.")
            continue
        verified = quote_in_source(cited.quote, source.chunk.evidence_text)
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
            unknown.append(marker)
            warnings.append(f"The answer refers to {marker}, which was not among the sources.")
            continue
        warnings.append(f"No supporting quote was given for {marker}.")
        citations.append(_citation(by_id[marker], "", verified=False))
        cited_ids.add(marker)
    return citations, unknown


def _unsupported_numbers(answer: str, allowed: set[str], calculated: Sequence[float]) -> list[str]:
    """Numbers in the answer that no cited source or verified calculation accounts for. Page
    references ("see page 7") are navigation, not claims, and are skipped."""
    text = _PAGE_REFERENCE.sub(" ", _MARKER.sub(" ", answer))
    unsupported: list[str] = []
    for number in extract_numbers(text):
        if number in allowed or number in unsupported or _rounds_from(number, calculated):
            continue
        unsupported.append(number)
    return unsupported


def _rounds_from(number: str, calculated: Sequence[float]) -> bool:
    """A verified calculation result restated with fewer decimals ("1.71x" for 1.7149)."""
    decimals = len(number.partition(".")[2])
    return any(round(value, decimals) == float(number) for value in calculated)


def _unconfirmed_numbers(answer: str, chunks: Collection[Chunk]) -> list[str]:
    flagged = {number for chunk in chunks for number in chunk.unconfirmed_numbers}
    stated = extract_numbers(_MARKER.sub(" ", answer))
    return [number for number in dict.fromkeys(stated) if number in flagged]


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
