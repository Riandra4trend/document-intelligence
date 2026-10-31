"""Layouts the sample report does not contain, but an unseen report might."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from docintel.ingestion import IngestedDocument, IngestionPipeline
from docintel.models import ContentKind
from tests.test_ingestion import EchoTranscriber

pytestmark = pytest.mark.integration

BODY = (
    "Our network grew steadily through the year and every region improved its service levels "
    "while costs stayed under control across all of our warehouses and line-haul routes."
)


def _ingest(path: Path, transcriber: EchoTranscriber | None = None) -> IngestedDocument:
    return IngestionPipeline(profile_name="test", transcriber=transcriber).run(path)


def _png(width: int = 400, height: int = 300) -> bytes:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pixmap.clear_with(200)
    png: bytes = pixmap.tobytes("png")
    return png


def test_rotated_scans_are_read_whole(tmp_path: Path) -> None:
    path = tmp_path / "rotated_scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()  # stored portrait, displayed landscape, as scanners often do
        page.insert_image(page.rect, stream=_png(842, 595), keep_proportion=False)
        page.set_rotation(90)
        doc.save(path)
    transcriber = EchoTranscriber()
    _ingest(path, transcriber)
    (region,) = transcriber.regions
    assert region.kind is ContentKind.SCANNED_PAGE
    assert (round(region.rect.width), round(region.rect.height)) == (842, 595)  # not cropped


def test_background_photo_does_not_swallow_native_text(tmp_path: Path) -> None:
    path = tmp_path / "background.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(page.rect, stream=_png(), keep_proportion=False)  # full-bleed photo
        page.insert_textbox(pymupdf.Rect(72, 100, 520, 400), BODY * 2, fontsize=11)
        doc.save(path)
    transcriber = EchoTranscriber()
    document = _ingest(path, transcriber)
    assert transcriber.regions == []
    assert any("Our network grew steadily" in e.text for e in document.elements)


def test_large_kpi_figures_are_content_not_headings(tmp_path: Path) -> None:
    path = tmp_path / "kpis.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), "Highlights", fontsize=22)
        page.insert_text((72, 160), "THB 7,560 m", fontsize=26)
        page.insert_text((72, 190), "Revenue (+9.4%)", fontsize=11)
        page.insert_textbox(pymupdf.Rect(72, 220, 520, 400), BODY, fontsize=11)
        doc.save(path)
    document = _ingest(path)
    assert any("THB 7,560 m" in e.text for e in document.elements)
    assert all(e.section == "Highlights" for e in document.elements)


def test_watermarks_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "watermarked.pdf"
    with pymupdf.open() as doc:
        for number in range(4):
            page = doc.new_page()
            page.insert_text((200, 420), "DRAFT", fontsize=40)
            page.insert_textbox(
                pymupdf.Rect(72, 100, 520, 300), f"Section {number}. {BODY}", fontsize=11
            )
        doc.save(path)
    document = _ingest(path)
    assert document.elements
    assert not any("DRAFT" in e.text or e.section == "DRAFT" for e in document.elements)


def test_two_column_pages_read_column_by_column(tmp_path: Path) -> None:
    path = tmp_path / "columns.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for row, top in enumerate((100, 220, 340)):
            page.insert_textbox(
                pymupdf.Rect(50, top, 280, top + 100), f"Left {row}. {BODY}", fontsize=9
            )
            page.insert_textbox(
                pymupdf.Rect(315, top, 545, top + 100), f"Right {row}. {BODY}", fontsize=9
            )
        doc.save(path)
    text = " ".join(e.text for e in _ingest(path).elements)
    order = [text.index(f"{side} {row}.") for side in ("Left", "Right") for row in range(3)]
    assert order == sorted(order)
