from pathlib import Path

from docintel.evaluation.dataset import EvalCase, load_cases
from docintel.evaluation.metrics import answer_correct, fact_in, failure_stage, recall_at_k
from docintel.models import (
    Answer,
    AnswerStatus,
    Citation,
    Conflict,
    ContentKind,
    ExtractionMethod,
    RetrievedChunk,
)
from tests.fakes import make_chunk

EVAL_SET = Path(__file__).parents[1] / "eval" / "questions.yaml"


def test_fact_matching_alternatives_ranges_and_percentages() -> None:
    assert fact_in("Lowest in November at 89.7%", "Nov | November")
    assert fact_in("about 1.715 times", "1.70..1.72")
    assert not fact_in("about 1.73 times", "1.70..1.72")
    assert fact_in("Indonesia was 31% of revenue", "31%")
    assert not fact_in("at 31 December 2025 in Indonesia", "31%")  # a date is not a percentage
    assert fact_in("revenue of 2305", "2,305")


def test_answer_facts_must_start_a_word() -> None:
    limit = "2.0 times | 2.0x | 2x | two times"
    assert not fact_in("Leverage was 1.72x", limit, word_start=True)  # "2x" inside "1.72x"
    assert fact_in("well within the 2x limit", limit, word_start=True)
    assert fact_in("lowest in November", "Nov", word_start=True)  # a prefix is still a match


def _case(**overrides: object) -> EvalCase:
    fields: dict[str, object] = {
        "id": "t1",
        "category": "conflict",
        "question": "How many electric trucks were added?",
        "expected_answer": "82",
        "key_facts": ["82", "96"],
        "evidence": [["82", "218"]],
        "conflict_required": True,
    }
    fields.update(overrides)
    return EvalCase.model_validate(fields)


def _answer(
    text: str,
    *,
    status: AnswerStatus = AnswerStatus.ANSWERED,
    cite: bool = True,
    conflicts: bool = True,
) -> Answer:
    chunk = make_chunk("c9", "fleet grew from 136 to 218, an increase of 82", page=9)
    citation = Citation(
        source_id="S1",
        chunk_id="c9",
        doc_id="doc-a",
        doc_title="T",
        page=9,
        kind=ContentKind.PROSE,
        method=ExtractionMethod.TEXT_LAYER,
        label=None,
        quote="x",
        verified=True,
    )
    return Answer(
        question="q",
        search_query="q",
        status=status,
        text=text,
        citations=[citation] if cite else [],
        conflicts=[Conflict(summary="96 vs 82", source_ids=["S1"])] if conflicts else [],
        sources=[RetrievedChunk(source_id="S1", rank=1, score=1.0, chunk=chunk)],
    )


def test_answer_correct_requires_facts_conflict_and_cited_evidence() -> None:
    case = _case()
    assert answer_correct(case, _answer("82 were added; the CEO letter says 96 [S1]."))
    assert not answer_correct(case, _answer("82 were added [S1]."))  # conflict value missing
    assert not answer_correct(case, _answer("82, not 96 [S1].", conflicts=False))
    assert not answer_correct(case, _answer("82, not 96.", cite=False))
    assert not answer_correct(case, _answer("82, not 96.", status=AnswerStatus.NOT_FOUND))


def test_failure_stage_blames_the_earliest_broken_stage() -> None:
    case = _case()
    wrong = _answer("96 [S1].")
    assert (
        failure_stage(case, wrong, extracted=False, in_context=False, correct=False) == "extraction"
    )
    assert (
        failure_stage(case, wrong, extracted=True, in_context=False, correct=False) == "retrieval"
    )
    assert (
        failure_stage(case, wrong, extracted=True, in_context=True, correct=False) == "generation"
    )
    refused = _answer("Not stated.", status=AnswerStatus.NOT_FOUND)
    assert (
        failure_stage(case, refused, extracted=True, in_context=True, correct=False)
        == "wrong refusal"
    )


def test_a_right_but_unverifiable_refusal_is_ungrounded_not_a_retrieval_miss() -> None:
    # q18 in the first full run: a correct refusal that added "one of four countries", a count the
    # verifier cannot find on the cited pages, while one evidence passage was not in context.
    case = _case(accept_status=["not_found"], key_facts=["580"], conflict_required=False)
    refusal = _answer("No exit: 580 staff remain [S1].", status=AnswerStatus.NOT_FOUND)
    refusal.grounded = False
    stage = failure_stage(case, refusal, extracted=True, in_context=False, correct=False)
    assert stage == "ungrounded"


def test_recall_counts_evidence_groups_found_in_any_chunk() -> None:
    case = _case(evidence=[["82", "218"], ["96", "electric"]])
    chunks = [make_chunk("a", "grew to 218, an increase of 82"), make_chunk("b", "unrelated")]
    assert recall_at_k(case, chunks) == 0.5


def test_evaluation_set_is_valid_and_balanced() -> None:
    cases = load_cases(EVAL_SET)
    assert 15 <= len(cases) <= 20
    should_not_answer = [case for case in cases if AnswerStatus.ANSWERED not in case.accept_status]
    assert sum(case.category == "unanswerable" for case in cases) >= 3
    assert len(should_not_answer) >= 3
    assert {"prose", "table", "chart", "infographic", "diagram", "scanned"} <= {
        c.category for c in cases
    }
