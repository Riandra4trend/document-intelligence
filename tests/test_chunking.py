from docintel.chunking import build_chunks
from docintel.models import ContentKind, Element, ExtractionMethod


def _element(
    index: int,
    text: str,
    *,
    page: int = 1,
    section: str = "S",
    kind: ContentKind = ContentKind.PROSE,
    label: str | None = None,
) -> Element:
    return Element(
        element_id=f"e{index}",
        doc_id="doc",
        page=page,
        kind=kind,
        method=ExtractionMethod.TEXT_LAYER,
        section=section,
        label=label,
        text=text,
    )


def test_prose_merges_within_a_page_and_section_only() -> None:
    elements = [
        _element(1, "First paragraph.", page=1),
        _element(2, "Second paragraph.", page=1),
        _element(3, "Next page paragraph.", page=2),
        _element(4, "New section paragraph.", page=2, section="Other"),
    ]
    chunks = build_chunks(elements, doc_title="Doc", target_tokens=350)
    assert [chunk.element_ids for chunk in chunks] == [["e1", "e2"], ["e3"], ["e4"]]
    assert all(len({chunk.page}) == 1 for chunk in chunks)


def test_tables_and_figures_stay_separate_from_prose() -> None:
    elements = [
        _element(1, "Intro."),
        _element(
            2, "| a | b |\n| --- | --- |\n| 1 | 2 |", kind=ContentKind.TABLE, label="Table 1. X"
        ),
        _element(3, "Outro."),
    ]
    chunks = build_chunks(elements, doc_title="Doc", target_tokens=350)
    assert [chunk.kind for chunk in chunks] == [
        ContentKind.PROSE,
        ContentKind.TABLE,
        ContentKind.PROSE,
    ]
    assert chunks[1].label == "Table 1. X"


def test_large_table_splits_by_rows_and_repeats_note_and_header() -> None:
    rows = "\n".join(f"| site-{i} | {i}% |" for i in range(200))
    text = f"Note (page 7): Only major sites are listed.\n\n| Code | Util |\n| --- | --- |\n{rows}"
    chunks = build_chunks(
        [_element(1, text, kind=ContentKind.TABLE, label="Table 2. Sites")],
        doc_title="Doc",
        target_tokens=200,
    )
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("Note (page 7): Only major sites are listed.")
        assert "| Code | Util |" in chunk.text
    all_rows = "".join(chunk.text for chunk in chunks)
    assert all(f"| site-{i} |" in all_rows for i in range(200))


def test_search_text_carries_the_breadcrumb() -> None:
    chunk = build_chunks(
        [
            _element(
                1,
                "| ID-CBT | 96% |",
                page=8,
                section="Facilities",
                kind=ContentKind.TABLE,
                label="Table 2. Major facilities (continued)",
            )
        ],
        doc_title="Annual Report",
        target_tokens=350,
    )[0]
    assert chunk.search_text.startswith(
        "Annual Report > Facilities > Table 2. Major facilities (continued) (page 8, table)"
    )
