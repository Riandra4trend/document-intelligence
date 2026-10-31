"""Native (vector) table extraction.

PyMuPDF's ``find_tables()`` locates the grid reliably, but its ``Table.extract()`` drops spaces and splits
thousands separators in report PDFs like this one ("Grossprofit", ``"6910\\n,"``). We therefore use it
only for geometry and re-read every cell from the word layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import pymupdf

from docintel.ingestion.layout import TextLine, is_caption
from docintel.text_utils import normalize_whitespace

_CAPTION_MAX_GAP_PT = 30.0

Word = tuple[Any, ...]  # PyMuPDF word tuple: x0, y0, x1, y1, text, block, line, word


@dataclass(frozen=True)
class ExtractedTable:
    rect: pymupdf.Rect
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str | None = None
    caption_rect: pymupdf.Rect | None = None
    continued: bool = False  # continuation of a table that started on an earlier page

    @property
    def label(self) -> str | None:
        if self.caption is None:
            return None
        return f"{self.caption} (continued)" if self.continued else self.caption

    def to_markdown(self, rows: Sequence[tuple[str, ...]] | None = None) -> str:
        body = self.rows if rows is None else rows
        lines = [_markdown_row(self.header), _markdown_row(tuple("---" for _ in self.header))]
        lines.extend(_markdown_row(row) for row in body)
        return "\n".join(lines)


def extract_tables(
    page: pymupdf.Page, lines: Sequence[TextLine], previous: ExtractedTable | None
) -> list[ExtractedTable]:
    """Tables on ``page`` in reading order. ``previous`` is the last table of the preceding page,
    used to recognise a continuation (identical header, no caption of its own)."""
    words: list[Word] = page.get_text("words")
    tables: list[ExtractedTable] = []
    for found in page.find_tables().tables:
        grid = _read_grid(found, words)
        if len(grid) < 2:
            continue
        rect = pymupdf.Rect(found.bbox)
        caption = _find_caption(rect, lines)
        table = ExtractedTable(
            rect=rect,
            header=grid[0],
            rows=tuple(grid[1:]),
            caption=caption.text if caption else None,
            caption_rect=caption.rect if caption else None,
        )
        if caption is None and previous is not None and _same_header(previous.header, table.header):
            table = replace(table, caption=previous.caption, continued=True)
        tables.append(table)
        previous = table
    return tables


def _read_grid(found: Any, words: Sequence[Word]) -> list[tuple[str, ...]]:
    rows: list[list[str]] = []
    for row in found.rows:
        rows.append([_cell_text(pymupdf.Rect(cell), words) if cell else "" for cell in row.cells])
    rows = [row for row in rows if any(row)]
    if not rows:
        return []
    keep = [col for col in range(len(rows[0])) if any(row[col] for row in rows)]
    return [tuple(row[col] for col in keep) for row in rows]


def _cell_text(cell: pymupdf.Rect, words: Sequence[Word]) -> str:
    inside = [
        word
        for word in words
        if cell.contains(pymupdf.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2))
    ]
    inside.sort(key=lambda word: (word[5], word[6], word[7]))
    return normalize_whitespace(" ".join(word[4] for word in inside))


def _find_caption(table_rect: pymupdf.Rect, lines: Sequence[TextLine]) -> TextLine | None:
    """The closest caption-like line just above the table (or, failing that, just below it)."""

    def horizontal_overlap(line: TextLine) -> bool:
        return line.rect.x1 > table_rect.x0 and line.rect.x0 < table_rect.x1

    candidates = [line for line in lines if is_caption(line.text) and horizontal_overlap(line)]
    above = [
        line for line in candidates if 0 <= table_rect.y0 - line.rect.y1 <= _CAPTION_MAX_GAP_PT
    ]
    if above:
        return min(above, key=lambda line: table_rect.y0 - line.rect.y1)
    below = [
        line for line in candidates if 0 <= line.rect.y0 - table_rect.y1 <= _CAPTION_MAX_GAP_PT
    ]
    return min(below, key=lambda line: line.rect.y0 - table_rect.y1) if below else None


def _same_header(first: Sequence[str], second: Sequence[str]) -> bool:
    return [cell.lower() for cell in first] == [cell.lower() for cell in second]


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"
