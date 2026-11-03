from pathlib import Path

import pymupdf

from docintel.ingestion.transcription import (
    FigureTranscription,
    OcrReader,
    VisionTranscriber,
    _group_into_rows,
    _unconfirmed_numbers,
)
from docintel.ingestion.visuals import VisualRegion
from docintel.models import ContentKind
from tests.fakes import FakeLLM


def _box(x: float, y: float, text: str, height: float = 30) -> list[object]:
    return [[[x, y], [x + 100, y], [x + 100, y + height], [x, y + height]], text, 0.99]


def test_ocr_rows_tolerate_skewed_scans() -> None:
    boxes = [
        _box(1100, 382, "420.00"),  # the right edge of a skewed row sits higher
        _box(120, 397, "Ambient pallet storage"),
        _box(700, 386, "per pallet per month"),
        _box(1100, 440, "780.00"),
        _box(120, 454, "Cold-chain pallet storage"),
    ]
    assert _group_into_rows(boxes) == [
        "Ambient pallet storage | per pallet per month | 420.00",
        "Cold-chain pallet storage | 780.00",
    ]


def test_unconfirmed_numbers_flags_values_ocr_did_not_see() -> None:
    transcribed = "| Q3 | 2,105 |\n| Q4 | 2,305 |"
    assert _unconfirmed_numbers(transcribed, ocr_text="2,305 2025", context="") == ["2105"]


def test_unconfirmed_numbers_accepts_values_ocr_glued_to_words() -> None:
    ocr = "Warehouses,566,000sqm\nApprovedbytheBoardofDirectorson12December2025"
    transcribed = "37 warehouses, 566,000 sqm. Approved on 12 December 2025."
    assert _unconfirmed_numbers(transcribed, ocr_text=ocr, context="") == ["37"]


def _region() -> VisualRegion:
    return VisualRegion(
        region_id="p5-v1",
        page=5,
        rect=pymupdf.Rect(0, 0, 10, 10),
        kind=ContentKind.FIGURE,
        png=b"png",
    )


def _transcription(kind: str = "chart", content: str = "| Q4 | 2,305 |") -> FigureTranscription:
    return FigureTranscription(
        kind=kind,  # type: ignore[arg-type]
        title="Figure 1. Revenue by quarter" if kind == "chart" else "",
        summary="Bar chart.",
        content_markdown=content,
        facts=["Revenue in Q4 2025 was THB 2,305 million."] if kind == "chart" else [],
        illegible=[],
    )


def test_vision_results_are_cached_on_disk(tmp_path: Path) -> None:
    llm = FakeLLM({FigureTranscription: lambda _: _transcription()})
    first = VisionTranscriber(llm, model="m", effort="low", cache_dir=tmp_path)
    transcript = first.transcribe(_region(), "context")
    assert transcript.label == "Figure 1. Revenue by quarter"
    assert "Revenue in Q4 2025 was THB 2,305 million." in transcript.text

    second = VisionTranscriber(llm, model="m", effort="low", cache_dir=tmp_path)
    second.transcribe(_region(), "context")
    assert len(llm.calls) == 1  # served from the cache

    VisionTranscriber(llm, model="other-model", effort="low", cache_dir=tmp_path).transcribe(
        _region(), "context"
    )
    assert len(llm.calls) == 2  # a different model is a different cache entry


def test_decorative_images_without_text_produce_nothing(tmp_path: Path) -> None:
    llm = FakeLLM({FigureTranscription: lambda _: _transcription(kind="decorative", content="")})
    transcript = VisionTranscriber(llm, model="m", effort="low", cache_dir=tmp_path).transcribe(
        _region(), "context"
    )
    assert transcript.is_empty


class BrokenOcr(OcrReader):
    def read_rows(self, png: bytes) -> list[str]:
        raise RuntimeError("onnxruntime session failed")


def test_a_failed_cross_check_keeps_the_transcript_and_flags_its_numbers(tmp_path: Path) -> None:
    llm = FakeLLM({FigureTranscription: lambda _: _transcription()})
    vision = VisionTranscriber(llm, model="m", effort="low", cache_dir=tmp_path, ocr=BrokenOcr())
    transcript = vision.transcribe(_region(), "context")
    assert "2,305" in transcript.text
    assert "2305" in transcript.unconfirmed_numbers
