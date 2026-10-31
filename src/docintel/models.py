"""Domain models shared by ingestion, retrieval, generation, the interfaces and evaluation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ContentKind(StrEnum):
    PROSE = "prose"
    TABLE = "table"
    FIGURE = "figure"  # chart, infographic, diagram or photo
    SCANNED_PAGE = "scanned_page"


class ExtractionMethod(StrEnum):
    TEXT_LAYER = "text_layer"
    TABLE_PARSER = "table_parser"
    OCR = "ocr"
    VISION = "vision"


class BBox(BaseModel):
    """Rectangle in PDF points with the origin at the top-left corner of the page."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float


class Element(BaseModel):
    """One unit of extracted content (paragraph, table segment, figure, scanned page) with provenance."""

    element_id: str
    doc_id: str
    page: int = Field(ge=1)
    kind: ContentKind
    method: ExtractionMethod
    section: str | None = None
    label: str | None = None
    text: str
    bbox: BBox | None = None
    warnings: list[str] = Field(default_factory=list)
    # Numbers a vision model read from an image that the OCR cross-check did not see.
    unconfirmed_numbers: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """The unit of retrieval. Never spans pages, so every citation resolves to exactly one page."""

    chunk_id: str
    doc_id: str
    doc_title: str
    page: int = Field(ge=1)
    kind: ContentKind
    method: ExtractionMethod
    section: str | None = None
    label: str | None = None
    text: str
    bbox: BBox | None = None
    element_ids: list[str]
    unconfirmed_numbers: list[str] = Field(default_factory=list)

    @property
    def context_header(self) -> str:
        """Deterministic breadcrumb prepended for search so headerless chunks stay findable."""
        crumb = " > ".join(part for part in (self.doc_title, self.section, self.label) if part)
        return f"{crumb} (page {self.page}, {self.kind.value})"

    @property
    def search_text(self) -> str:
        return f"{self.context_header}\n{self.text}"

    @property
    def evidence_text(self) -> str:
        """What a citation may legitimately rely on: the document's own words (title, section,
        label, content), without the generated page header whose page number is not evidence."""
        return "\n".join(
            part for part in (self.doc_title, self.section, self.label, self.text) if part
        )


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class DocumentRecord(BaseModel):
    doc_id: str
    title: str
    source_filename: str
    sha256: str
    page_count: int
    profile: str
    ingested_at: datetime
    element_counts: dict[str, int]
    usage: TokenUsage = Field(default_factory=TokenUsage)  # model spend during ingestion
    warnings: list[str] = Field(default_factory=list)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    PARTIAL = (
        "partial"  # part of the question is supported, the rest is explicitly flagged as missing
    )
    NOT_FOUND = "not_found"  # honest refusal: the documents do not support an answer


class RetrievedChunk(BaseModel):
    source_id: str  # "S1", "S2", ... as shown to the model
    rank: int
    score: float
    chunk: Chunk


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int
    kind: ContentKind
    method: ExtractionMethod  # how the cited text was obtained (text layer, table, vision, OCR)
    label: str | None
    quote: str
    verified: bool  # the quote was found in the cited source by deterministic matching
    bbox: BBox | None = None


class Conflict(BaseModel):
    summary: str
    source_ids: list[str]


class Answer(BaseModel):
    question: str
    search_query: str  # standalone form of the question used for retrieval (differs for follow-ups)
    status: AnswerStatus
    text: str
    grounded: bool = False  # refusal, or verified evidence and no numbers missing from cited pages
    citations: list[Citation] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    calculation: str | None = None
    warnings: list[str] = Field(default_factory=list)
    sources: list[RetrievedChunk] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model: str | None = None


class ConversationTurn(BaseModel):
    question: str
    answer: str
