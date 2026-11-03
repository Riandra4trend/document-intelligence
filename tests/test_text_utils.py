from docintel.text_utils import canonical_number, extract_numbers, fold_for_matching


def test_canonical_number_ignores_separators_and_trailing_zeros() -> None:
    assert canonical_number("8,420") == "8420"
    assert canonical_number("1,150.00") == "1150"
    assert canonical_number("94.0") == "94"
    assert canonical_number("2.40") == "2.4"
    assert canonical_number("0.42") == "0.42"


def test_extract_numbers_skips_labels_glued_to_letters() -> None:
    assert extract_numbers("Q4 revenue was THB 2,305 million [S2], CO2e fell") == ["2305"]


def test_extract_numbers_reads_number_words_but_not_one() -> None:
    assert extract_numbers("Open four new facilities, one in Thailand") == ["4"]
    assert extract_numbers("below 65% for two consecutive quarters") == ["65", "2"]


def test_loose_extraction_reads_numbers_ocr_glued_to_words() -> None:
    # Real RapidOCR output from the sample report (p3 KPI tile, p13 scan).
    assert extract_numbers("Warehouses,566,000sqm", loose=True) == ["566000"]
    assert extract_numbers("BoardofDirectorson12December2025", loose=True) == ["12", "2025"]
    assert extract_numbers("1,234,567", loose=True) == ["1234567"]  # never a fragment of a number
    assert extract_numbers("Warehouses,566,000sqm") == []  # claims stay strict


def test_fold_for_matching_normalises_case_pipes_dashes_and_separators() -> None:
    raw = (
        "| Revenue | 6,910 | 7,655 |  Bangkok \N{EN DASH} Hat Yai \N{RIGHT SINGLE QUOTATION MARK}s"
    )
    folded = fold_for_matching(raw)
    assert folded == "revenue 6910 7655 bangkok - hat yai 's"
