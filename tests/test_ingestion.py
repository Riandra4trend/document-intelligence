"""Ingestion against the real report (offline) and against synthetic edge cases."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from docintel.ingestion import IngestedDocument, IngestionPipeline
from docintel.ingestion.transcription import Transcript
from docintel.ingestion.visuals import VisualRegion
from docintel.models import ContentKind, ExtractionMethod, TokenUsage

pytestmark = pytest.mark.integration


class EchoTranscriber:
    """Stands in for the vision model: records every region it is asked to read."""

    method = ExtractionMethod.VISION
    usage = TokenUsage()

    def __init__(self) -> None:
        self.regions: list[VisualRegion] = []

    def transcribe(self, region: VisualRegion, context: str) -> Transcript:
        self.regions.append(region)
        return Transcript(text=f"transcript of {region.region_id}", label=None, method=self.method)


@pytest.fixture(scope="module")
def text_only(report_pdf: Path) -> IngestedDocument:
    return IngestionPipeline(profile_name="text", transcriber=None).run(report_pdf)


def test_document_identity_and_furniture(text_only: IngestedDocument) -> None:
    assert text_only.record.page_count == 13
    assert text_only.record.title == "Kirana Logistics Group Annual Report 2025"
    assert not any("assessment use only" in element.text for element in text_only.elements)


def test_tables_are_clean_captioned_and_continued(text_only: IngestedDocument) -> None:
    tables = {
        element.label: element
        for element in text_only.elements
        if element.kind is ContentKind.TABLE
    }
    assert (
        "| Gross profit | 1,451 | 1,646 | 1,853 |"
        in tables["Table 1. Five-line financial summary"].text
    )
    continued = tables["Table 2. Major facilities at 31 December 2025 (continued)"]
    assert continued.page == 8
    assert continued.section == "Facilities and network"  # carried over from page 7
    assert (
        "| ID-CBT | Cibitung, Bekasi | Indonesia | Cold chain | 21,000 | 96% | 2019 |"
        in continued.text
    )
    assert continued.text.startswith(
        "Note from the report text: At the end of 2025 we operated 37 warehouses."
    )


def test_sections_follow_headings(text_only: IngestedDocument) -> None:
    errata = next(
        element for element in text_only.elements if "The correct figure is 82" in element.text
    )
    assert errata.section == "Appendix A: Glossary and errata > Errata"
    ev_paragraph = next(
        element for element in text_only.elements if "an increase of 82" in element.text
    )
    assert ev_paragraph.section == "Fleet and sustainability"


def test_text_profile_reports_what_it_skipped(text_only: IngestedDocument) -> None:
    assert (
        "Pages 1, 3, 5, 6, 7, 9: figure not transcribed (profile 'text')."
        in text_only.record.warnings
    )
    assert "Page 13: scanned_page not transcribed (profile 'text')." in text_only.record.warnings


def test_every_visual_region_reaches_the_transcriber(report_pdf: Path) -> None:
    transcriber = EchoTranscriber()
    document = IngestionPipeline(profile_name="vision", transcriber=transcriber).run(report_pdf)
    assert sorted(region.page for region in transcriber.regions) == [1, 3, 5, 5, 6, 7, 9, 13]
    scan = next(region for region in transcriber.regions if region.page == 13)
    assert scan.kind is ContentKind.SCANNED_PAGE
    scanned = next(
        element for element in document.elements if element.kind is ContentKind.SCANNED_PAGE
    )
    assert scanned.section == "Scanned page 13"  # no title transcribed, so no inherited section


def test_one_failing_page_does_not_fail_the_document(
    report_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docintel.ingestion.pipeline as pipeline_module

    real_extract = pipeline_module.extract_tables

    def flaky_extract(page: pymupdf.Page, lines: object, previous: object) -> object:
        if page.number == 3:
            raise RuntimeError("synthetic parser crash")
        return real_extract(page, lines, previous)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline_module, "extract_tables", flaky_extract)
    transcriber = EchoTranscriber()
    document = IngestionPipeline(profile_name="vision", transcriber=transcriber).run(report_pdf)
    assert any("Page 4: layout analysis failed" in warning for warning in document.record.warnings)
    page_four = [element for element in document.elements if element.page == 4]
    assert [element.kind for element in page_four] == [ContentKind.SCANNED_PAGE]
    assert any(element.page == 5 for element in document.elements)  # later pages unaffected


class BrokenTranscriber(EchoTranscriber):
    def transcribe(self, region: VisualRegion, context: str) -> Transcript:
        raise RuntimeError("onnxruntime session failed")


def test_a_failing_fallback_does_not_fail_the_document(report_pdf: Path) -> None:
    pipeline = IngestionPipeline(
        profile_name="vision", transcriber=BrokenTranscriber(), fallback=BrokenTranscriber()
    )
    document = pipeline.run(report_pdf)
    assert any("OCR fallback failed too" in warning for warning in document.record.warnings)
    assert any(element.page == 4 for element in document.elements)  # text and tables survive


def test_vector_chart_is_detected_and_captioned(tmp_path: Path) -> None:
    path = tmp_path / "vector_chart.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 80), "Volumes grew in every quarter of the year.", fontsize=10)
        page.draw_line((90, 400), (430, 400))  # x axis joins the bars into one drawing cluster
        page.draw_line((90, 200), (90, 400))
        for i, height in enumerate([80, 110, 140, 170, 120, 150, 90, 160]):
            x0 = 100 + i * 40
            page.draw_rect(
                pymupdf.Rect(x0, 400 - height, x0 + 25, 400), color=(0, 0, 0), fill=(0.2, 0.4, 0.6)
            )
            page.insert_text((x0 + 2, 395 - height), str(height), fontsize=7)
        page.insert_text((90, 425), "Figure 1. Quarterly volumes", fontsize=9)
        doc.save(path)

    transcriber = EchoTranscriber()
    document = IngestionPipeline(profile_name="vision", transcriber=transcriber).run(path)
    figures = [element for element in document.elements if element.kind is ContentKind.FIGURE]
    assert len(figures) == 1
    assert figures[0].label == "Figure 1. Quarterly volumes"
    prose = " ".join(
        element.text for element in document.elements if element.kind is ContentKind.PROSE
    )
    assert "Volumes grew" in prose
    assert "170" not in prose  # chart data labels belong to the figure, not to the prose
