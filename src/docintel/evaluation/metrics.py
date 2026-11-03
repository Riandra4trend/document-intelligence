"""Deterministic evaluation metrics: ingestion coverage, retrieval quality and answer correctness."""

from __future__ import annotations

import re
from collections.abc import Sequence

from docintel.evaluation.dataset import EvalCase
from docintel.models import Answer, AnswerStatus, Chunk
from docintel.text_utils import canonical_number, extract_numbers, fold_for_matching

_NUMERIC_ONLY = re.compile(r"^[\d.,%\s]+$")
_RANGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*\.\.\s*(\d+(?:\.\d+)?)\s*$")
_PERCENTAGE = re.compile(r"(?<![A-Za-z\d.,])(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*%")


def fact_in(text: str, fact: str, *, word_start: bool = False) -> bool:
    """``fact`` may list alternatives ("Nov | November") or a numeric range ("1.70..1.72").
    Numbers match by value ("2,305" == "2305", "94.0" == "94"); words case-insensitively.

    ``word_start`` is for checking answers: a phrase must begin a word, so "2x" is not found in
    "1.72x". Evidence is matched without it because OCR glues words ("outinScheduleC")."""
    return any(
        _alternative_in(text, alternative.strip(), word_start=word_start)
        for alternative in fact.split("|")
    )


def _alternative_in(text: str, alternative: str, *, word_start: bool) -> bool:
    if match := _RANGE.match(alternative):
        low, high = float(match.group(1)), float(match.group(2))
        return any(low <= float(number) <= high for number in extract_numbers(text))
    if _NUMERIC_ONLY.match(alternative):
        wanted = extract_numbers(alternative)
        # "31%" must be a percentage in the text, not the 31 of "31 December".
        available = _percentages(text) if "%" in alternative else extract_numbers(text)
        return bool(wanted) and set(wanted) <= set(available)
    needle, haystack = fold_for_matching(alternative), fold_for_matching(text)
    if not word_start:
        return needle in haystack
    return re.search(rf"(?<!\w){re.escape(needle)}", haystack) is not None


def _percentages(text: str) -> list[str]:
    return [canonical_number(match) for match in _PERCENTAGE.findall(text)]


def group_in(text: str, group: Sequence[str]) -> bool:
    return all(fact_in(text, token) for token in group)


# Ingestion ---------------------------------------------------------------------------------------


def evidence_extracted(case: EvalCase, corpus: Sequence[Chunk]) -> bool:
    """Every evidence group is present, whole, in at least one extracted chunk. If not, no later
    stage could have produced a grounded answer, so the failure belongs to extraction."""
    return all(
        any(group_in(chunk.search_text, group) for chunk in corpus) for group in case.evidence
    )


# Retrieval ---------------------------------------------------------------------------------------


def hit_at_k(case: EvalCase, ranked: Sequence[Chunk], k: int) -> bool:
    return any(
        group_in(chunk.search_text, group) for chunk in ranked[:k] for group in case.evidence
    )


def recall_at_k(case: EvalCase, ranked: Sequence[Chunk], k: int | None = None) -> float:
    top = ranked if k is None else ranked[:k]
    found = sum(any(group_in(chunk.search_text, group) for chunk in top) for group in case.evidence)
    return found / len(case.evidence)


def reciprocal_rank(case: EvalCase, ranked: Sequence[Chunk]) -> float:
    for rank, chunk in enumerate(ranked, start=1):
        if any(group_in(chunk.search_text, group) for group in case.evidence):
            return 1.0 / rank
    return 0.0


# Answers -----------------------------------------------------------------------------------------


def answer_correct(case: EvalCase, answer: Answer) -> bool:
    """Right behaviour (status), every key fact, nothing invented, conflicts surfaced when required,
    and - for any non-refusal - at least one citation pointing at a chunk that holds evidence.

    For questions that should not be answered, the reply must also be grounded: a polite refusal
    that slips in an unsupported figure ("about THB 6,240 million") is still a wrong answer."""
    should_not_answer = AnswerStatus.ANSWERED not in case.accept_status
    return (
        right_behaviour(case, answer)
        and (not should_not_answer or answer.grounded)
        and (
            answer.status is AnswerStatus.NOT_FOUND
            or not case.evidence
            or cites_evidence(case, answer)
        )
    )


def right_behaviour(case: EvalCase, answer: Answer) -> bool:
    """Everything about the reply except its grounding: status, key facts, no invented values, and
    the conflict reported when one is required."""
    text = answer.text
    return (
        answer.status in case.accept_status
        and all(fact_in(text, fact, word_start=True) for fact in case.key_facts)
        and not any(fact_in(text, banned, word_start=True) for banned in case.must_not_include)
        and (not case.conflict_required or bool(answer.conflicts))
    )


def cites_evidence(case: EvalCase, answer: Answer) -> bool:
    cited = {citation.chunk_id for citation in answer.citations}
    texts = [
        source.chunk.search_text for source in answer.sources if source.chunk.chunk_id in cited
    ]
    return any(group_in(text, group) for group in case.evidence for text in texts)


def citation_page_precision(case: EvalCase, answer: Answer) -> float | None:
    pages = [citation.page for citation in answer.citations]
    accepted = set(case.evidence_pages) | set(case.acceptable_pages)
    if not pages or not accepted:
        return None
    return sum(page in accepted for page in pages) / len(pages)


def failure_stage(
    case: EvalCase, answer: Answer, *, extracted: bool, in_context: bool, correct: bool
) -> str | None:
    """Attribute a wrong answer to the earliest pipeline stage that lost what it needed. A reply
    that behaved correctly but failed verification is "ungrounded", whatever else was missing from
    the context: it had what it needed and added a figure the cited pages do not support."""
    if correct:
        return None
    if case.needs_evidence and not extracted:
        return "extraction"
    if right_behaviour(case, answer) and not answer.grounded:
        return "ungrounded"
    if case.needs_evidence and not in_context:
        return "retrieval"
    if answer.status not in case.accept_status:
        return "wrong refusal" if answer.status is AnswerStatus.NOT_FOUND else "unsupported answer"
    return "generation"
