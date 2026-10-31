"""Detection and rendering of visual content: raster figures, vector graphics and scanned pages.

Facts that live only inside charts, infographics, diagrams or scans are invisible to the text layer, so
every such region is rendered to PNG and handed to a transcriber (vision model or OCR).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import pymupdf

from docintel.ingestion.layout import TextLine, overlap_fraction
from docintel.models import ContentKind

_MIN_FIGURE_AREA = 0.02  # of the page: ignores logos, icons and bullets
_MIN_FIGURE_SIDE_PT = 36.0
_SCANNED_MAX_NATIVE_WORDS = 20
_BACKGROUND_MIN_WORDS = 20  # native words printed over a raster image that make it a background
_SCANNED_MIN_IMAGE_COVER = 0.5
_MIN_VECTOR_PATHS = 8  # a chart has many paths; table shading and boxes have one or two
_MIN_VECTOR_AREA = 0.03
_MAX_RENDER_SIDE_PX = 1568  # the vision model downsamples anything larger


@dataclass(frozen=True)
class VisualRegion:
    region_id: str
    page: int  # 1-based
    rect: pymupdf.Rect
    kind: ContentKind  # FIGURE or SCANNED_PAGE
    png: bytes


def find_visual_regions(
    page: pymupdf.Page,
    *,
    text_lines: Sequence[TextLine],
    table_rects: Sequence[pymupdf.Rect],
    ignored_images: Collection[int] = frozenset(),
) -> list[tuple[pymupdf.Rect, ContentKind]]:
    """``text_lines`` is the page's native body text (no furniture, no tables)."""
    page_area = page.rect.width * page.rect.height
    images = _image_rects(page, ignored_images)
    native_words = sum(len(line.text.split()) for line in text_lines)
    image_cover = sum(_area(rect) for rect in images) / page_area  # tiled scans count in full
    if (
        images
        and native_words < _SCANNED_MAX_NATIVE_WORDS
        and image_cover >= _SCANNED_MIN_IMAGE_COVER
    ):
        # The scanned area itself, so native page furniture around it is not transcribed twice.
        scan = pymupdf.Rect(images[0])
        for rect in images[1:]:
            scan |= rect
        return [(scan, ContentKind.SCANNED_PAGE)]

    figures = [
        rect
        for rect in images
        if _area(rect) >= _MIN_FIGURE_AREA * page_area
        and min(rect.width, rect.height) >= _MIN_FIGURE_SIDE_PT
        # A photo with readable native text printed over it is a background, not a figure:
        # treating it as one would replace extractable text with a transcription.
        and _words_inside(rect, text_lines) < _BACKGROUND_MIN_WORDS
    ]
    figures += _vector_graphics(page, table_rects, page_area)
    return [(rect, ContentKind.FIGURE) for rect in _merge_overlapping(figures)]


def _words_inside(rect: pymupdf.Rect, lines: Sequence[TextLine]) -> int:
    return sum(len(line.text.split()) for line in lines if overlap_fraction(line.rect, rect) > 0.5)


def render_png(page: pymupdf.Page, rect: pymupdf.Rect, dpi: int) -> bytes:
    zoom = dpi / 72
    longest_px = max(rect.width, rect.height) * zoom
    if longest_px > _MAX_RENDER_SIDE_PX:
        zoom *= _MAX_RENDER_SIDE_PX / longest_px
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect, alpha=False)
    png: bytes = pixmap.tobytes("png")
    return png


def _image_rects(page: pymupdf.Page, ignored: Collection[int]) -> list[pymupdf.Rect]:
    rects: list[pymupdf.Rect] = []
    for image in page.get_images(full=True):
        if image[0] in ignored:
            continue
        for rect in page.get_image_rects(image[0]):
            clipped = pymupdf.Rect(rect) & page.rect
            if not clipped.is_empty:
                rects.append(clipped)
    return rects


def _vector_graphics(
    page: pymupdf.Page, table_rects: Sequence[pymupdf.Rect], page_area: float
) -> list[pymupdf.Rect]:
    drawings = page.get_drawings()
    if len(drawings) < _MIN_VECTOR_PATHS:
        return []
    path_rects = [pymupdf.Rect(drawing["rect"]) for drawing in drawings]
    regions: list[pymupdf.Rect] = []
    for found in page.cluster_drawings(drawings=drawings):
        cluster = pymupdf.Rect(found)
        if _area(cluster) < _MIN_VECTOR_AREA * page_area:
            continue
        if any(overlap_fraction(cluster, table) > 0.3 for table in table_rects):
            continue
        paths = len([rect for rect in path_rects if cluster.contains(_center(rect))])
        if paths >= _MIN_VECTOR_PATHS:
            regions.append(cluster)
    return regions


def _merge_overlapping(rects: Sequence[pymupdf.Rect]) -> list[pymupdf.Rect]:
    merged = [pymupdf.Rect(rect) for rect in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                smaller = merged[i] if _area(merged[i]) <= _area(merged[j]) else merged[j]
                larger = merged[j] if smaller is merged[i] else merged[i]
                if overlap_fraction(smaller, larger) > 0.5:
                    merged[i] = merged[i] | merged[j]
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(merged, key=lambda rect: (rect.y0, rect.x0))


def _area(rect: pymupdf.Rect) -> float:
    return float(max(0.0, rect.width) * max(0.0, rect.height))


def _center(rect: pymupdf.Rect) -> pymupdf.Point:
    return pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
