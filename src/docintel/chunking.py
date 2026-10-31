"""Structure-aware chunking.

Boundaries follow the document's own structure instead of a fixed window: consecutive paragraphs merge
within one page and section up to a token target; tables, figures and scans stay whole so a value is
never separated from its header or title. Chunks never cross a page, so every citation resolves to one
page. No overlap is needed because no boundary cuts through a sentence or a table row; the section
breadcrumb in each chunk's search text supplies the surrounding context instead.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

from docintel.models import BBox, Chunk, ContentKind, Element
from docintel.text_utils import approx_tokens

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_OVERSIZE_FACTOR = 3  # atomic elements are split only beyond 3x the target


def build_chunks(elements: Sequence[Element], *, doc_title: str, target_tokens: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    pending: list[Element] = []

    def flush() -> None:
        if pending:
            text = "\n\n".join(element.text for element in pending)
            chunks.append(_make_chunk(doc_title, pending, text, len(chunks)))
            pending.clear()

    for element in elements:
        if element.kind is ContentKind.PROSE:
            if pending and not _can_merge(pending, element, target_tokens):
                flush()
            if approx_tokens(element.text) > _OVERSIZE_FACTOR * target_tokens:
                flush()
                for part in _split_prose(element.text, target_tokens):
                    chunks.append(_make_chunk(doc_title, [element], part, len(chunks)))
                continue
            pending.append(element)
            continue
        flush()
        for part in _split_atomic(element, target_tokens):
            chunks.append(_make_chunk(doc_title, [element], part, len(chunks)))
    flush()
    return chunks


def _can_merge(pending: Sequence[Element], element: Element, target_tokens: int) -> bool:
    last = pending[-1]
    same_place = (last.page, last.section) == (element.page, element.section)
    size = sum(approx_tokens(item.text) for item in pending) + approx_tokens(element.text)
    return same_place and size <= target_tokens


def _split_prose(text: str, target_tokens: int) -> Iterator[str]:
    part: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if part and approx_tokens(" ".join([*part, sentence])) > target_tokens:
            yield " ".join(part)
            part = []
        part.append(sentence)
    if part:
        yield " ".join(part)


def _split_atomic(element: Element, target_tokens: int) -> Iterator[str]:
    """Split oversized tables by rows (note and header repeated in every part) and oversized
    transcripts by blocks (title repeated); everything else is returned whole.

    Tables get the tighter limit: digits and pipes tokenize densely, and the local embedding and
    reranking models stop reading at 512 tokens, so rows beyond that would be invisible to them."""
    is_table = element.kind is ContentKind.TABLE
    limit = target_tokens if is_table else _OVERSIZE_FACTOR * target_tokens
    text = element.text
    if approx_tokens(text) <= limit:
        yield text
        return
    lines = text.splitlines()
    header_row = next((i for i, line in enumerate(lines) if line.startswith("|")), None)
    if is_table and header_row is not None and len(lines) > header_row + 2:
        prefix, rows = lines[: header_row + 2], lines[header_row + 2 :]  # note, header, separator
        yield from _pack(rows, prefix=prefix, limit=limit, joiner="\n")
        return
    blocks, joiner = text.split("\n\n"), "\n\n"
    if len(blocks) < 2:  # OCR transcripts have no blank lines: pack them by line instead
        blocks, joiner = text.splitlines(), "\n"
    yield from _pack(blocks[1:], prefix=blocks[:1], limit=limit, joiner=joiner)


def _pack(items: Sequence[str], *, prefix: Sequence[str], limit: int, joiner: str) -> Iterator[str]:
    """Group items into parts that each start with ``prefix``. Never drops content: a single item
    larger than the limit becomes its own oversized part, and no items still yields the prefix."""
    part: list[str] = []
    produced = False
    for item in items:
        if part and approx_tokens(joiner.join([*prefix, *part, item])) > limit:
            yield joiner.join([*prefix, *part])
            produced = True
            part = []
        part.append(item)
    if part or not produced:
        yield joiner.join([*prefix, *part])


def _make_chunk(doc_title: str, elements: Sequence[Element], text: str, index: int) -> Chunk:
    first = elements[0]
    return Chunk(
        chunk_id=f"{first.doc_id}-c{index:04d}",
        doc_id=first.doc_id,
        doc_title=doc_title,
        page=first.page,
        kind=first.kind,
        method=first.method,
        section=first.section,
        label=first.label,
        text=text,
        bbox=_union([element.bbox for element in elements if element.bbox is not None]),
        element_ids=[element.element_id for element in elements],
        unconfirmed_numbers=list(
            dict.fromkeys(number for element in elements for number in element.unconfirmed_numbers)
        ),
    )


def _union(boxes: Sequence[BBox]) -> BBox | None:
    if not boxes:
        return None
    return BBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )
