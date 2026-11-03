"""PDF ingestion: route each piece of page content to the right extractor and keep exact provenance.

Pass 1 lays out every page into reading-order items: headings, paragraphs, tables and visual regions.
Pass 2 transcribes the visual regions concurrently (vision model or OCR).
Pass 3 emits ``Element``s, carrying the section breadcrumb across pages.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from docintel.errors import IngestionError, LLMError
from docintel.ingestion.layout import (
    DocumentStyle,
    TextBlock,
    is_caption,
    overlap_fraction,
    read_lines,
    styled_blocks,
)
from docintel.ingestion.tables import ExtractedTable, extract_tables
from docintel.ingestion.transcription import Transcriber, Transcript, describe_context
from docintel.ingestion.visuals import VisualRegion, find_visual_regions, render_png
from docintel.models import (
    BBox,
    ContentKind,
    DocumentRecord,
    Element,
    ExtractionMethod,
    TokenUsage,
)
from docintel.text_utils import normalize_whitespace

logger = logging.getLogger(__name__)

_CAPTION_GAP_PT = 30.0
_PLACEHOLDER_TITLES = {"", "untitled", "(unspecified)", "unknown", "none"}
_TABLE_REFERENCE = re.compile(r"(table|exhibit|schedule)\s+[A-Z]?\d+[A-Za-z]?", re.IGNORECASE)
_SCOPE_NOTE_MAX_CHARS = 600
_BROKEN_TEXT_RATIO = 0.05
_COLUMN_SLACK_PT = 5.0
_MIN_COLUMN_ITEMS = 3  # items needed on each side of the middle to call a page two-column


@dataclass(frozen=True)
class IngestedDocument:
    record: DocumentRecord
    elements: list[Element]


@dataclass(frozen=True)
class _Heading:
    rect: pymupdf.Rect
    text: str
    level: int


@dataclass(frozen=True)
class _Paragraph:
    rect: pymupdf.Rect
    text: str


@dataclass(frozen=True)
class _Table:
    rect: pymupdf.Rect
    table: ExtractedTable


@dataclass(frozen=True)
class _Visual:
    rect: pymupdf.Rect
    region: VisualRegion
    caption: str | None  # native caption printed next to the region, if any


_Content = _Paragraph | _Table | _Visual
_PageItem = _Heading | _Content


@dataclass(frozen=True)
class _Placed:
    """A content item with its page number and the section breadcrumb in force at its position."""

    page: int
    item: _Content
    section: str | None


class IngestionPipeline:
    def __init__(
        self,
        *,
        profile_name: str,
        transcriber: Transcriber | None,
        fallback: Transcriber | None = None,
        render_dpi: int = 200,
        workers: int = 4,
    ) -> None:
        self._profile_name = profile_name
        self._transcriber = transcriber
        self._fallback = fallback
        self._render_dpi = render_dpi
        self._workers = workers

    def run(self, pdf_path: Path) -> IngestedDocument:
        pdf_bytes = pdf_path.read_bytes()
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        with _open_normalised(pdf_bytes, pdf_path.name) as doc:
            style = DocumentStyle.analyze(doc)
            title = _document_title(doc, pdf_path, style)
            doc_id = _document_id(pdf_path, sha256)
            pages: list[tuple[int, list[_PageItem]]] = []
            warnings: list[str] = []
            previous_table: ExtractedTable | None = None
            for page in doc.pages():
                items, previous_table, page_warnings = self._layout_page_safely(
                    page, style, previous_table
                )
                pages.append((page.number + 1, items))
                warnings += page_warnings
            page_count = doc.page_count

        placed = _assign_sections(pages)
        transcripts = self._transcribe(placed, pages, title)
        elements, element_warnings = _build_elements(
            doc_id, placed, transcripts, self._profile_name
        )
        elements = _attach_scope_notes(elements)
        warnings += element_warnings
        usage = self._transcriber.usage if self._transcriber else TokenUsage()
        record = DocumentRecord(
            doc_id=doc_id,
            title=title,
            source_filename=pdf_path.name,
            sha256=sha256,
            page_count=page_count,
            profile=self._profile_name,
            ingested_at=datetime.now(UTC),
            element_counts=dict(Counter(element.kind.value for element in elements)),
            usage=usage,
            warnings=_consolidate(warnings),
        )
        logger.info("Ingested %s: %d elements from %d pages", doc_id, len(elements), page_count)
        return IngestedDocument(record=record, elements=elements)

    def _layout_page_safely(
        self, page: pymupdf.Page, style: DocumentStyle, previous_table: ExtractedTable | None
    ) -> tuple[list[_PageItem], ExtractedTable | None, list[str]]:
        """Lay out one page; never let an odd page abort the document. A page whose text layer is
        unreadable, or whose layout analysis fails, is transcribed as a whole-page image instead."""
        number = page.number + 1
        try:
            if _has_broken_text_layer(page):
                note = f"Page {number}: unreadable text layer (unmapped font); handled as an image."
                return self._whole_page(page), None, [note]
            items, last_table = self._layout_page(page, style, previous_table)
        except Exception as exc:  # isolation boundary: one bad page must not fail the document
            logger.exception("Layout analysis failed on page %d", number)
            note = f"Page {number}: layout analysis failed ({exc}); handled as an image."
            return self._whole_page(page), None, [note]
        return items, last_table, []

    def _whole_page(self, page: pymupdf.Page) -> list[_PageItem]:
        number = page.number + 1
        if self._transcriber is None:  # text-only profile: keep whatever plain text there is
            text = normalize_whitespace(page.get_text())
            return [_Paragraph(pymupdf.Rect(page.rect), text)] if text else []
        rect = pymupdf.Rect(page.rect)
        region = VisualRegion(
            region_id=f"p{number}-page",
            page=number,
            rect=rect,
            kind=ContentKind.SCANNED_PAGE,
            png=render_png(page, rect, self._render_dpi),
        )
        return [_Visual(rect, region, None)]

    def _layout_page(
        self, page: pymupdf.Page, style: DocumentStyle, previous_table: ExtractedTable | None
    ) -> tuple[list[_PageItem], ExtractedTable | None]:
        number = page.number + 1
        blocks = [
            kept
            for block in read_lines(page)
            if (kept := [line for line in block if not style.is_furniture(line, page.rect)])
        ]
        lines = [line for block in blocks for line in block]

        tables = extract_tables(page, lines, previous_table)
        claimed = [table.rect for table in tables]
        claimed += [table.caption_rect for table in tables if table.caption_rect is not None]
        regions = find_visual_regions(
            page,
            text_lines=[line for line in lines if not _inside(line.rect, claimed)],
            table_rects=[table.rect for table in tables],
            ignored_images=style.repeated_images,
        )
        region_rects = [rect for rect, _ in regions]

        text_blocks = [
            block
            for block_lines in blocks
            for block in styled_blocks(block_lines)
            if not _inside(block.rect, claimed + region_rects)
        ]
        captions, text_blocks = _attach_figure_captions(text_blocks, region_rects)

        items: list[_PageItem] = [_Table(table.rect, table) for table in tables]
        for index, (rect, kind) in enumerate(regions):
            region = VisualRegion(
                region_id=f"p{number}-v{index + 1}",
                page=number,
                rect=rect,
                kind=kind,
                png=render_png(page, rect, self._render_dpi),
            )
            items.append(_Visual(rect, region, captions.get(index)))
        for block in text_blocks:
            level = style.heading_level(block)
            items.append(
                _Heading(block.rect, block.text, level)
                if level
                else _Paragraph(block.rect, block.text)
            )
        return _reading_order(items, page.rect), (tables[-1] if tables else None)

    def _transcribe(
        self, placed: Sequence[_Placed], pages: Sequence[tuple[int, list[_PageItem]]], title: str
    ) -> dict[str, Transcript]:
        transcriber = self._transcriber
        visuals = [(entry, entry.item) for entry in placed if isinstance(entry.item, _Visual)]
        if transcriber is None or not visuals:
            return {}
        page_text = {
            number: "\n".join(item.text for item in items if isinstance(item, _Paragraph))
            for number, items in pages
        }

        def transcribe(entry: _Placed, visual: _Visual) -> Transcript:
            context = describe_context(
                doc_title=title,
                page=entry.page,
                section=entry.section,
                page_text=page_text[entry.page],
            )
            region = visual.region
            try:
                return transcriber.transcribe(region, context)
            except Exception as exc:  # one bad figure must not fail the document
                logger.warning("Transcription failed for %s: %s", region.region_id, exc)
                reason = _failure_reason(exc)
            if self._fallback is not None:
                try:
                    fallback = self._fallback.transcribe(region, context)
                except Exception as exc:  # same boundary, or a broken OCR install aborts the run
                    logger.warning("Fallback failed for %s: %s", region.region_id, exc)
                    reason += f"; OCR fallback failed too ({_failure_reason(exc)})"
                else:
                    note = f"Vision transcription failed ({reason}); OCR used instead."
                    return replace(fallback, warnings=[*fallback.warnings, note])
            return Transcript(
                text="",
                label=None,
                method=transcriber.method,
                warnings=[f"Could not transcribe this {region.kind.value} ({reason})."],
            )

        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            results = list(pool.map(lambda pair: transcribe(*pair), visuals))
        return {
            visual.region.region_id: transcript
            for (_, visual), transcript in zip(visuals, results, strict=True)
        }


def _assign_sections(pages: Sequence[tuple[int, list[_PageItem]]]) -> list[_Placed]:
    """Walk items in reading order; headings update the breadcrumb, content inherits it."""
    top: str | None = None
    sub: str | None = None
    placed: list[_Placed] = []
    for number, items in pages:
        for item in items:
            if isinstance(item, _Heading):
                if item.level == 1:
                    top, sub = item.text, None
                else:
                    sub = item.text
                continue
            section = " > ".join(part for part in (top, sub) if part) or None
            placed.append(_Placed(number, item, section))
    return placed


def _build_elements(
    doc_id: str,
    placed: Sequence[_Placed],
    transcripts: dict[str, Transcript],
    profile_name: str,
) -> tuple[list[Element], list[str]]:
    elements: list[Element] = []
    warnings: list[str] = []
    for entry in placed:
        element_id = f"{doc_id}-p{entry.page:03d}-e{len(elements) + 1:03d}"
        item = entry.item
        if isinstance(item, _Paragraph):
            elements.append(
                Element(
                    element_id=element_id,
                    doc_id=doc_id,
                    page=entry.page,
                    kind=ContentKind.PROSE,
                    method=ExtractionMethod.TEXT_LAYER,
                    section=entry.section,
                    text=item.text,
                    bbox=_bbox(item.rect),
                )
            )
        elif isinstance(item, _Table):
            elements.append(
                Element(
                    element_id=element_id,
                    doc_id=doc_id,
                    page=entry.page,
                    kind=ContentKind.TABLE,
                    method=ExtractionMethod.TABLE_PARSER,
                    section=entry.section,
                    label=item.table.label,
                    text=item.table.to_markdown(),
                    bbox=_bbox(item.rect),
                )
            )
        else:
            transcript = transcripts.get(item.region.region_id)
            if transcript is None:
                warnings.append(
                    f"Page {entry.page}: {item.region.kind.value} not transcribed "
                    f"(profile '{profile_name}')."
                )
                continue
            warnings.extend(f"Page {entry.page}: {warning}" for warning in transcript.warnings)
            if transcript.is_empty:
                continue  # decorative image without text, or a failure already reported above
            section = entry.section
            if item.region.kind is ContentKind.SCANNED_PAGE:
                # A scan is often an appendix or attachment: its own title beats the section
                # carried over from earlier pages, which would mislabel it.
                section = transcript.label or f"Scanned page {entry.page}"
            elements.append(
                Element(
                    element_id=element_id,
                    doc_id=doc_id,
                    page=entry.page,
                    kind=item.region.kind,
                    method=transcript.method,
                    section=section,
                    label=item.caption or transcript.label,
                    text=transcript.text,
                    bbox=_bbox(item.rect),
                    warnings=transcript.warnings,
                    unconfirmed_numbers=transcript.unconfirmed_numbers,
                )
            )
    return elements, warnings


def _attach_figure_captions(
    blocks: Sequence[TextBlock], regions: Sequence[pymupdf.Rect]
) -> tuple[dict[int, str], list[TextBlock]]:
    """Native "Figure N." captions printed next to a visual region become that region's label."""
    captions: dict[int, str] = {}
    remaining: list[TextBlock] = []
    for block in blocks:
        target = _nearest_region(block.rect, regions) if is_caption(block.text) else None
        if target is not None and target not in captions:
            captions[target] = block.text
        else:
            remaining.append(block)
    return captions, remaining


def _nearest_region(rect: pymupdf.Rect, regions: Sequence[pymupdf.Rect]) -> int | None:
    best: tuple[float, int] | None = None
    for index, region in enumerate(regions):
        if rect.x1 <= region.x0 or rect.x0 >= region.x1:
            continue
        gap = min(abs(region.y0 - rect.y1), abs(rect.y0 - region.y1))
        if gap <= _CAPTION_GAP_PT and (best is None or gap < best[0]):
            best = (gap, index)
    return best[1] if best else None


def _open_normalised(pdf_bytes: bytes, name: str) -> pymupdf.Document:
    """Open the PDF and remove page rotation, so text, images, drawings and renders all share one
    coordinate space (the displayed one, which the web UI's page images also use)."""
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise IngestionError(f"Cannot open {name} as a PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise IngestionError(f"{name} is password-protected.")
    if doc.page_count == 0:
        doc.close()
        raise IngestionError(f"{name} has no pages.")
    rotated = [page for page in doc.pages() if page.rotation]
    if not rotated:
        return doc
    for page in rotated:
        page.remove_rotation()
    normalised = pymupdf.open(stream=doc.tobytes(), filetype="pdf")  # reload: geometry is cached
    doc.close()
    return normalised


def _reading_order(items: Sequence[_PageItem], page_rect: pymupdf.Rect) -> list[_PageItem]:
    """Top to bottom; on a two-column page, the left column before the right one between
    full-width items (titles, tables, figures) that span both."""

    def by_position(item: _PageItem) -> tuple[int, float]:
        return round(item.rect.y0), item.rect.x0

    middle = (page_rect.x0 + page_rect.x1) / 2
    left = [item for item in items if item.rect.x1 <= middle + _COLUMN_SLACK_PT]
    right = [i for i in items if i not in left and i.rect.x0 >= middle - _COLUMN_SLACK_PT]
    if len(left) < _MIN_COLUMN_ITEMS or len(right) < _MIN_COLUMN_ITEMS:
        return sorted(items, key=by_position)
    spanning = sorted((i for i in items if i not in left and i not in right), key=by_position)
    ordered: list[_PageItem] = []
    pending_left, pending_right = sorted(left, key=by_position), sorted(right, key=by_position)
    for barrier in [*spanning, None]:
        limit = barrier.rect.y0 if barrier is not None else float("inf")
        for column in (pending_left, pending_right):
            while column and column[0].rect.y0 < limit:
                ordered.append(column.pop(0))
        if barrier is not None:
            ordered.append(barrier)
    return ordered


def _inside(rect: pymupdf.Rect, regions: Sequence[pymupdf.Rect]) -> bool:
    return any(overlap_fraction(rect, region) > 0.5 for region in regions)


def _bbox(rect: pymupdf.Rect) -> BBox:
    return BBox(x0=rect.x0, y0=rect.y0, x1=rect.x1, y1=rect.y1)


def _attach_scope_notes(elements: Sequence[Element]) -> list[Element]:
    """Copy the paragraph that introduces a table ("Table 2 lists the 23 major facilities ...; smaller
    sites are not listed") into every segment of that table, so scope caveats travel with the numbers
    instead of being left behind in a prose chunk that retrieval may not return."""
    return [_with_scope_note(element, elements) for element in elements]


def _with_scope_note(table: Element, elements: Sequence[Element]) -> Element:
    reference = _TABLE_REFERENCE.match(table.label or "")
    if table.kind is not ContentKind.TABLE or reference is None:
        return table
    mention = re.compile(rf"\b{re.escape(reference.group(0))}\b", re.IGNORECASE)
    note = next(
        (
            other
            for other in elements
            if other.kind is ContentKind.PROSE
            and other.page in (table.page, table.page - 1)
            and mention.search(other.text)
        ),
        None,
    )
    if note is None:
        return table
    prefix = f"Note from the report text: {note.text[:_SCOPE_NOTE_MAX_CHARS]}"
    return table.model_copy(update={"text": f"{prefix}\n\n{table.text}"})


def _consolidate(warnings: Sequence[str]) -> list[str]:
    """Merge identical per-page warnings into one line: "Pages 1, 3, 5: OCR only: ..."."""
    pages_by_message: dict[str, list[str]] = {}
    for warning in warnings:
        prefix, separator, message = warning.partition(": ")
        if separator and prefix.startswith("Page "):
            pages_by_message.setdefault(message, []).append(prefix.removeprefix("Page "))
        else:
            pages_by_message.setdefault(warning, [])
    consolidated = []
    for message, pages in pages_by_message.items():
        unique = list(dict.fromkeys(pages))
        if not unique:
            consolidated.append(message)
        else:
            label = "Page" if len(unique) == 1 else "Pages"
            consolidated.append(f"{label} {', '.join(unique)}: {message}")
    return consolidated


def _failure_reason(exc: Exception) -> str:
    return str(exc) if isinstance(exc, LLMError) else type(exc).__name__


def _has_broken_text_layer(page: pymupdf.Page) -> bool:
    """True when the text layer is mostly unmapped glyphs (fonts without a Unicode map)."""
    text = "".join(page.get_text().split())
    unmapped = text.count("\N{REPLACEMENT CHARACTER}")
    return len(text) >= 50 and unmapped / len(text) > _BROKEN_TEXT_RATIO


def _document_title(doc: pymupdf.Document, path: Path, style: DocumentStyle) -> str:
    """PDF metadata title, else the largest text on the first page, else the file name."""
    title = str((doc.metadata or {}).get("title") or "").strip()
    if title.lower() not in _PLACEHOLDER_TITLES:
        return title
    if style.first_page_title:
        return style.first_page_title
    return path.stem.replace("_", " ").strip()


def _document_id(path: Path, sha256: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:48] or "document"
    return f"{slug}-{sha256[:8]}"
