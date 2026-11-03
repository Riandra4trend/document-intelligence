"""The verifier is the last line of defence against made-up answers, so it is tested with
deliberately broken ("mutated") answers as well as good ones."""

from docintel.generation.arithmetic import check_calculation
from docintel.generation.prompts import CitedQuote, DraftAnswer
from docintel.generation.verification import quote_in_source, verify
from docintel.models import ContentKind, ExtractionMethod, RetrievedChunk
from tests.fakes import make_chunk

TABLE = (
    "| THB million | 2023 | 2024 | 2025 |\n| --- | --- | --- | --- |\n"
    "| EBITDA | 1,036 | 1,186 | 1,347 |\n| Net debt (31 Dec) | 1,880 | 2,050 | 2,310 |"
)
SITES = (
    "| Code | Location | Utilisation 2025 |\n| --- | --- | --- |\n"
    "| TH-LCB | Laem Chabang, Chonburi | 93% |\n| ID-CKR | Cikarang, Bekasi | 94% |"
)
LIMIT = "Net debt remains within our internal limit of 2.0 times EBITDA."


def _source(source_id: str, text: str, **chunk: object) -> RetrievedChunk:
    return RetrievedChunk(
        source_id=source_id, rank=1, score=1.0, chunk=make_chunk(f"c-{source_id}", text, **chunk)
    )


SOURCES = [
    _source("S1", TABLE, page=4, kind=ContentKind.TABLE, label="Table 1"),
    _source("S2", LIMIT, page=4),
    _source("S3", SITES, page=7, kind=ContentKind.TABLE, label="Table 2"),
]
EBITDA_ROW = ("S1", "EBITDA | 1,036 | 1,186 | 1,347")
SITE_ROW = ("S3", "TH-LCB | Laem Chabang, Chonburi | 93%")


def _draft(
    answer: str,
    citations: list[tuple[str, str]],
    *,
    calculation: str = "",
    status: str = "answered",
) -> DraftAnswer:
    return DraftAnswer(
        status=status,  # type: ignore[arg-type]
        answer=answer,
        citations=[CitedQuote(source_id=sid, quote=quote) for sid, quote in citations],
        conflicts=[],
        calculation=calculation,
    )


# Quotes ------------------------------------------------------------------------------------------


def test_quotes_tolerate_formatting_but_not_changed_content() -> None:
    assert quote_in_source("EBITDA 1,036 1,186 1,347", TABLE)
    assert quote_in_source("net debt remains within our internal limit", LIMIT)
    assert quote_in_source("Cold-chain pallet storage", "Cold-chainpalletstorage(2-8C)")  # OCR glue
    assert quote_in_source("Net debt remains ... 2.0 times EBITDA", LIMIT)
    assert not quote_in_source("EBITDA 1,036 1,186 1,348", TABLE)  # one digit changed
    assert not quote_in_source("| ID-CKR | Cikarang, Bekasi | 93% |", SITES)  # another row's value
    assert not quote_in_source("net debt does not remain within our internal limit", LIMIT)


# Grounding ---------------------------------------------------------------------------------------


def test_good_answer_is_grounded() -> None:
    draft = _draft("EBITDA was THB 1,347 million in 2025 [S1].", [EBITDA_ROW])
    result = verify(draft, SOURCES, "What was EBITDA in 2025?")
    assert result.grounded and result.warnings == []
    assert result.citations[0].page == 4 and result.citations[0].verified


def test_one_unverified_citation_makes_the_answer_ungrounded() -> None:
    draft = _draft(
        "EBITDA was THB 1,347 million [S1] and net debt is within the limit [S2].",
        [EBITDA_ROW, ("S2", "net debt is far below any limit")],
    )
    assert not verify(draft, SOURCES, "q").grounded


def test_mutation_absent_number_is_caught() -> None:
    result = verify(_draft("EBITDA was THB 1,400 million [S1].", [EBITDA_ROW]), SOURCES, "EBITDA?")
    assert not result.grounded
    assert any("1400" in warning for warning in result.warnings)


def test_mutation_numeric_false_premise_is_caught() -> None:
    question = "Why did EBITDA fall to THB 900 million?"
    result = verify(_draft("EBITDA fell to THB 900 million [S1].", [EBITDA_ROW]), SOURCES, question)
    assert not result.grounded
    assert any("900 (only in the question)" in warning for warning in result.warnings)


def test_a_refusal_may_restate_the_premise_it_rejects() -> None:
    draft = _draft(
        "The report does not show EBITDA falling to THB 900 million.", [], status="not_found"
    )
    assert verify(draft, SOURCES, "Why did EBITDA fall to THB 900 million?").grounded


def test_page_numbers_in_generated_headers_are_not_evidence() -> None:
    # The S3 chunk is on page 7: "7 sites" must not be grounded by the page number.
    assert not verify(_draft("7 sites are listed [S3].", [SITE_ROW]), SOURCES, "How many?").grounded


def test_counts_are_verified_by_listing_the_items() -> None:
    good = _draft("2 sites are listed [S3].", [SITE_ROW], calculation="count(TH-LCB, ID-CKR) = 2")
    assert verify(good, SOURCES, "How many sites?").grounded
    padded = _draft(
        "3 sites are listed [S3].", [SITE_ROW], calculation="count(TH-LCB, ID-CKR, TH-XYZ) = 3"
    )
    assert not verify(padded, SOURCES, "How many sites?").grounded


def test_mutation_wrong_row_value_is_not_caught_by_design() -> None:
    # 1,186 is the 2024 figure. It occurs in the cited row, so string checks cannot tell it was
    # read from the wrong column: the cited row shown to the reader is the safeguard (README).
    draft = _draft("EBITDA was THB 1,186 million in 2025 [S1].", [EBITDA_ROW])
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


def test_calculation_results_may_be_restated_rounded() -> None:
    draft = _draft(
        "Net debt was about 1.71 times EBITDA, a calculated figure, within the 2.0 limit [S1][S2].",
        [EBITDA_ROW, ("S2", "internal limit of 2.0 times EBITDA")],
        calculation="2,310 / 1,347 = 1.715",
    )
    result = verify(draft, SOURCES, "What was leverage?")
    assert result.grounded, result.warnings


def test_numbers_the_ocr_cross_check_could_not_confirm_are_flagged() -> None:
    chunk = make_chunk(
        "c9", "| Q4 | 2,305 |", page=5, kind=ContentKind.FIGURE, method=ExtractionMethod.VISION
    ).model_copy(update={"unconfirmed_numbers": ["2305"]})
    chart = RetrievedChunk(source_id="S9", rank=1, score=1.0, chunk=chunk)
    draft = _draft("Q4 revenue was THB 2,305 million [S9].", [("S9", "| Q4 | 2,305 |")])
    result = verify(draft, [chart], "What was Q4 revenue?")
    assert not result.grounded
    assert any("not confirmed by OCR" in warning for warning in result.warnings)


def test_unknown_sources_and_unquoted_markers_are_reported() -> None:
    result = verify(_draft("EBITDA rose [S1][S9].", [("S7", "anything")]), SOURCES, "q")
    assert any("unknown source S7" in warning for warning in result.warnings)
    assert any("S9" in warning for warning in result.warnings)
    assert [citation.source_id for citation in result.citations] == ["S1"]
    assert not result.grounded


def test_refusal_without_citations_is_grounded() -> None:
    draft = _draft("The report does not say.", [], status="not_found")
    assert verify(draft, SOURCES, "What was revenue in 2022?").grounded


# Arithmetic --------------------------------------------------------------------------------------

EVIDENCE = {"2310", "1347", "8420", "7655", "38", "34", "31", "2305", "2105"}


def _ok(calculation: str) -> bool:
    return check_calculation(calculation, EVIDENCE, "TH-LCB Laem Chabang ID-CKR Cikarang").ok


def test_arithmetic_accepts_correct_steps_in_their_natural_forms() -> None:
    assert _ok("2,310 / 1,347 = 1.715")
    assert _ok("(8,420 - 7,655) / 7,655 = 10.0%")  # ratio printed as a percentage
    assert _ok("(8,420 - 7,655) / 7,655 x 100 = 10.0%")  # explicit x 100
    assert _ok("38% - 34% = 4 pp")  # percentage-point difference
    assert _ok("8,420 x 31% = 2,610")  # share of a total
    assert _ok("7,655 - 8,420 = -765")  # negative result keeps its sign
    assert _ok("Q4 2,305 - Q3 2,105 = 200")  # labels around operands are ignored
    assert _ok("8,420 - 7,655 = 765; 765 / 7,655 = 0.0999")  # later steps build on earlier ones
    assert _ok("count(TH-LCB, ID-CKR) = 2")
    assert _ok("Net debt / EBITDA = 2,310 / 1,347 = 1.71")  # a label on the left is skipped
    assert _ok("2,310 / 1,347 = 1.715 = 1.71")  # each link of a chain is a step


def test_arithmetic_rejects_wrong_or_unsourced_steps() -> None:
    assert not _ok("2,310 / 1,347 = 1.72")  # rounded the wrong way
    assert not _ok("8,420 + 7,655 = 16,090")  # off by 15: no relative slack
    assert not _ok("(8,420 - 7,655) / 7,655 = 0.1%")  # a ratio is not 0.1%
    assert not _ok("2,310 / 1,186 = 1.948")  # operand not cited
    assert not _ok("1 + 1 + 1 = 3")  # counting must name the items
    assert not _ok("count(TH-LCB, TH-LCB) = 2")  # an item listed twice
    assert not _ok("roughly two")
    assert not _ok("8,420 - 7,655 = 2,305 = 2,305")  # a wrong first link in a chain
    assert not _ok("2,310 / 1,347 = 1.715 = 1.72")  # 1.7149 rounds to 1.71, not via 1.715 to 1.72


def test_counted_names_with_commas_are_separated_by_pipes() -> None:
    evidence = "| ID-CKR | Cikarang, Bekasi | 94% |\n| ID-CBT | Cibitung, Bekasi | 96% |"
    check = check_calculation("count(Cikarang, Bekasi | Cibitung, Bekasi) = 2", EVIDENCE, evidence)
    assert check.ok
