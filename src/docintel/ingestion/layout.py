"""Page layout primitives on top of PyMuPDF: styled text blocks, page furniture and heading levels."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import pymupdf

from docintel.text_utils import extract_numbers, normalize_whitespace

logger = logging.getLogger(__name__)

_FURNITURE_BAND = 0.08  # running headers/footers live in the top and bottom 8% of the page
_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")
_CAPTION = re.compile(r"^(table|figure|exhibit|chart|schedule)\s+[\w.-]+\b", re.IGNORECASE)
_BOLD_FLAG = 16
_MAX_HEADING_WORDS = 12
_BULLETS = ("•", "▪", "◦", "●")
_REPEATED_IMAGE_PAGES = 3  # an image on this many pages is a logo or background, not content
_MAX_WATERMARK_WORDS = 4
_SECTION_NUMBER = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+(?=[A-Z])")  # "3.1 Revenue"
_YEAR = re.compile(r"(?:19|20)\d{2}")


@dataclass(frozen=True)
class TextLine:
    text: str
    rect: pymupdf.Rect
    size: float
    bold: bool


@dataclass(frozen=True)
class TextBlock:
    """Consecutive lines of one block that share a style (so a heading never merges into prose)."""

    lines: tuple[TextLine, ...]

    @property
    def rect(self) -> pymupdf.Rect:
        rect = pymupdf.Rect(self.lines[0].rect)
        for line in self.lines[1:]:
            rect |= line.rect
        return rect

    @property
    def size(self) -> float:
        return self.lines[0].size

    @property
    def bold(self) -> bool:
        return self.lines[0].bold

    @property
    def text(self) -> str:
        text = ""
        for line in self.lines:
            if not text:
                text = line.text
            elif text.endswith("-") and line.text[:1].islower():
                text = text[:-1] + line.text  # re-join a hyphenated word
            elif line.text.startswith(_BULLETS):
                text += "\n" + line.text  # keep bullet items on their own line
            else:
                text += " " + line.text
        return text


def read_lines(page: pymupdf.Page) -> list[list[TextLine]]:
    """Text lines grouped by PyMuPDF block, with the dominant font size and boldness per line."""
    blocks: list[list[TextLine]] = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        lines: list[TextLine] = []
        for line in block["lines"]:
            raw = "".join(span["text"] for span in line["spans"])
            text = normalize_whitespace(unicodedata.normalize("NFKC", raw))  # "ﬁ" -> "fi"
            styled = [span for span in line["spans"] if span["text"].strip()]  # style from glyphs
            if not text or not styled:
                continue
            weights = Counter[float]()
            for span in styled:
                weights[round(span["size"], 1)] += len(span["text"].strip())
            bold = all(
                span["flags"] & _BOLD_FLAG or "bold" in span["font"].lower() for span in styled
            )
            lines.append(
                TextLine(text, pymupdf.Rect(line["bbox"]), weights.most_common(1)[0][0], bold)
            )
        if lines:
            blocks.append(lines)
    return blocks


def styled_blocks(lines: Sequence[TextLine]) -> Iterator[TextBlock]:
    """Split one block's lines into runs of identical style."""
    run: list[TextLine] = []
    for line in lines:
        if run and (line.size, line.bold) != (run[-1].size, run[-1].bold):
            yield TextBlock(tuple(run))
            run = []
        run.append(line)
    if run:
        yield TextBlock(tuple(run))


def is_caption(text: str) -> bool:
    return bool(_CAPTION.match(text))


@dataclass(frozen=True)
class DocumentStyle:
    """Document-wide layout facts: page furniture (repeated header/footer text and images such as
    logos), the body font size, and the most prominent text on the first page."""

    furniture_keys: frozenset[str]  # running headers and footers (margin bands)
    watermark_keys: frozenset[str]  # text repeated on most pages anywhere ("DRAFT", "Confidential")
    repeated_images: frozenset[int]  # image xrefs placed on many pages
    body_size: float
    first_page_title: str | None

    @classmethod
    def analyze(cls, doc: pymupdf.Document) -> DocumentStyle:
        margin_pages: Counter[str] = Counter()
        anywhere_pages: Counter[str] = Counter()
        image_pages: Counter[int] = Counter()
        sizes: Counter[float] = Counter()
        first_page_lines: list[TextLine] = []
        for page in doc.pages():
            try:
                blocks = read_lines(page)
                images = {image[0] for image in page.get_images(full=True)}
            except Exception:  # a page that cannot be read here is isolated later, in layout
                logger.exception("Style analysis skipped page %d", page.number + 1)
                continue
            margin_keys, keys = set(), set()
            for line in (line for block in blocks for line in block):
                sizes[line.size] += len(line.text)
                keys.add(_furniture_key(line.text))
                if _in_margin_band(line.rect, page.rect):
                    margin_keys.add(_furniture_key(line.text))
                elif page.number == 0:
                    first_page_lines.append(line)
            margin_pages.update(margin_keys)
            anywhere_pages.update(keys)
            image_pages.update(images)
        margin_threshold = max(2, math.ceil(0.5 * doc.page_count))
        watermark_threshold = max(3, math.ceil(0.6 * doc.page_count))
        # Only short repeated text is a watermark; repeated sentences may be real (boilerplate) text.
        watermarks = frozenset(
            k
            for k, n in anywhere_pages.items()
            if n >= watermark_threshold and len(k.split()) <= _MAX_WATERMARK_WORDS
        )
        title_candidates = [
            line for line in first_page_lines if _furniture_key(line.text) not in watermarks
        ]
        title_line = max(title_candidates, key=lambda line: line.size, default=None)
        return cls(
            furniture_keys=frozenset(k for k, n in margin_pages.items() if n >= margin_threshold),
            watermark_keys=watermarks,
            repeated_images=frozenset(
                xref for xref, n in image_pages.items() if n >= _REPEATED_IMAGE_PAGES
            ),
            body_size=sizes.most_common(1)[0][0] if sizes else 10.0,
            first_page_title=title_line.text if title_line and len(title_line.text) > 3 else None,
        )

    def is_furniture(self, line: TextLine, page_rect: pymupdf.Rect) -> bool:
        key = _furniture_key(line.text)
        if key in self.watermark_keys:
            return True
        if not _in_margin_band(line.rect, page_rect):
            return False
        return key in self.furniture_keys or bool(_PAGE_NUMBER.match(line.text))

    def heading_level(self, block: TextBlock) -> int | None:
        """1 for section titles, 2 for sub-headings, None for body text, captions and table text.

        Large text carrying figures ("THB 8,420 m", "41.6 million") is content - a KPI tile - not a
        heading; numbered section titles ("3.1 Revenue") and years ("Outlook for 2026") are fine."""
        text = block.text
        if (
            is_caption(text)
            or len(text.split()) > _MAX_HEADING_WORDS
            or block.size < self.body_size
            or _carries_figures(text)
            or (text.endswith(".") and len(text.split()) > 3)
        ):
            return None
        if block.size >= self.body_size * 1.45:
            return 1
        if block.size >= self.body_size + 1.0 or (block.bold and not text.endswith((".", ","))):
            return 2
        return None


def _carries_figures(text: str) -> bool:
    body = _SECTION_NUMBER.sub("", text)
    return any(not _YEAR.fullmatch(number) for number in extract_numbers(body))


def _in_margin_band(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    band = page_rect.height * _FURNITURE_BAND
    return bool(rect.y1 <= page_rect.y0 + band or rect.y0 >= page_rect.y1 - band)


def _furniture_key(text: str) -> str:
    return _DIGITS.sub("#", text.lower())


def overlap_fraction(inner: pymupdf.Rect, outer: pymupdf.Rect) -> float:
    """Share of ``inner``'s area that lies inside ``outer`` (0 when they do not intersect)."""
    width = min(inner.x1, outer.x1) - max(inner.x0, outer.x0)
    height = min(inner.y1, outer.y1) - max(inner.y0, outer.y0)
    area = inner.width * inner.height
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return float((width * height) / area)
