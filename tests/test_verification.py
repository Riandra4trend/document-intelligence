"""The verifier is the last line of defence against made-up answers, so it is tested with
deliberately broken ("mutated") answers as well as good ones."""

from docintel.generation.arithmetic import check_calculation
from docintel.generation.prompts import CitedQuote, DraftAnswer
from docintel.generation.verification import quote_in_source, verify
from docintel.models import ContentKind, RetrievedChunk
from tests.fakes import make_chunk

TABLE = (
    "| THB million | 2023 | 2024 | 2025 |\n| --- | --- | --- | --- |\n"
    "| EBITDA | 1,036 | 1,186 | 1,347 |\n| Net debt (31 Dec) | 1,880 | 2,050 | 2,310 |"
)
SOURCES = [
    RetrievedChunk(
        source_id="S1",
        rank=1,
        score=1.0,
        chunk=make_chunk("c1", TABLE, page=4, kind=ContentKind.TABLE, label="Table 1"),
    ),
    RetrievedChunk(
        source_id="S2",
        rank=2,
        score=0.5,
        chunk=make_chunk(
            "c2", "Net debt remains within our internal limit of 2.0 times EBITDA.", page=4
        ),
    ),
]


def _draft(answer: str, citations: list[tuple[str, str]], calculation: str = "") -> DraftAnswer:
    return DraftAnswer(
        status="answered",
        answer=answer,
        citations=[CitedQuote(source_id=sid, quote=quote) for sid, quote in citations],
        conflicts=[],
        calculation=calculation,
    )


def test_quote_matching_tolerates_formatting_but_not_changed_figures() -> None:
    assert quote_in_source("EBITDA 1,036 1,186 1,347", TABLE)
    assert quote_in_source("net debt remains within our internal limit", SOURCES[1].chunk.text)
    assert not quote_in_source("EBITDA 1,036 1,186 1,348", TABLE)  # one digit changed
    assert not quote_in_source("Revenue rose sharply", TABLE)


def test_good_answer_is_grounded() -> None:
    draft = _draft(
        "EBITDA was THB 1,347 million in 2025 [S1].", [("S1", "EBITDA | 1,036 | 1,186 | 1,347")]
    )
    result = verify(draft, SOURCES, "What was EBITDA in 2025?")
    assert result.grounded
    assert result.warnings == []
    assert result.citations[0].page == 4 and result.citations[0].verified


def test_mutation_absent_number_is_caught() -> None:
    draft = _draft("EBITDA was THB 1,400 million [S1].", [("S1", "EBITDA | 1,036 | 1,186 | 1,347")])
    result = verify(draft, SOURCES, "What was EBITDA?")
    assert not result.grounded
    assert any("1400" in warning for warning in result.warnings)


def test_mutation_wrong_row_value_is_not_caught_by_design() -> None:
    # 1,186 is the 2024 figure. It occurs in the cited table, so string checks cannot tell it was
    # read from the wrong column: the cited row shown to the reader is the safeguard (README).
    draft = _draft(
        "EBITDA was THB 1,186 million in 2025 [S1].", [("S1", "EBITDA | 1,036 | 1,186 | 1,347")]
    )
    assert verify(draft, SOURCES, "What was EBITDA in 2025?").grounded


def test_mutation_wrong_arithmetic_is_caught() -> None:
    draft = _draft(
        "Leverage was about 1.9x, a calculated figure [S1].",
        [("S1", "Net debt (31 Dec) | 1,880 | 2,050 | 2,310")],
        calculation="2,310 / 1,347 = 1.9",
    )
    result = verify(draft, SOURCES, "What was leverage?")
    assert not result.grounded
    assert any("Calculation could not be verified" in warning for warning in result.warnings)


def test_correct_calculation_result_counts_as_supported() -> None:
    draft = _draft(
        "Net debt was about 1.715 times EBITDA, a calculated figure, within the 2.0 limit [S1][S2].",
        [("S1", "EBITDA | 1,036 | 1,186 | 1,347"), ("S2", "internal limit of 2.0 times EBITDA")],
        calculation="2,310 / 1,347 = 1.715",
    )
    result = verify(draft, SOURCES, "What was leverage?")
    assert result.grounded, result.warnings


def test_unknown_sources_and_unquoted_markers_are_reported() -> None:
    draft = _draft("EBITDA rose [S1][S9].", [("S7", "anything")])
    result = verify(draft, SOURCES, "q")
    assert any("unknown source S7" in warning for warning in result.warnings)
    assert any("S9" in warning for warning in result.warnings)
    assert [citation.source_id for citation in result.citations] == ["S1"]
    assert not result.grounded


def test_refusal_is_grounded_without_citations() -> None:
    draft = DraftAnswer(
        status="not_found",
        answer="The report does not say.",
        citations=[],
        conflicts=[],
        calculation="",
    )
    assert verify(draft, SOURCES, "What was revenue in 2022?").grounded


def test_check_calculation_rules() -> None:
    evidence = {"2310", "1347", "8420", "7655"}
    assert check_calculation("2,310 / 1,347 = 1.715", evidence).ok
    assert check_calculation("(8,420 - 7,655) / 7,655 = 10.0%", evidence).ok
    assert check_calculation("(8,420 - 7,655) / 7,655 x 100 = 10.0%", evidence).ok
    assert not check_calculation("2,310 / 1,347 = 1.72", evidence).ok  # wrong rounding
    assert not check_calculation("2,310 / 1,186 = 1.948", evidence).ok  # operand not cited
    assert not check_calculation("roughly two", evidence).ok
