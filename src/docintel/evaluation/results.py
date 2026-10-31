"""Result records of an evaluation run (shared by the runner and the report)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

K_VALUES = (1, 3, 6, 10)


class Arm(StrEnum):
    """How questions are answered: through retrieval, or with the whole document in context."""

    RAG = "rag"
    FULL = "full"


class CoverageRow(BaseModel):
    profile: str
    by_category: dict[str, tuple[int, int]]  # category -> (cases with evidence extracted, cases)

    @property
    def overall(self) -> tuple[int, int]:
        return (
            sum(found for found, _ in self.by_category.values()),
            sum(total for _, total in self.by_category.values()),
        )


class RetrievalRow(BaseModel):
    profile: str
    mode: str
    questions: str  # "original" wording or "paraphrased"
    cases: int
    hit_at: dict[int, float]
    mrr: float
    context_recall: float  # share of evidence groups in what the model actually sees
    p50_latency_ms: float
    misses: list[str]  # ids with no evidence in the model's context


class CaseResult(BaseModel):
    id: str
    arm: str
    run: int
    category: str
    question: str
    expected_answer: str
    accept_status: list[str]
    status: str
    answer: str
    grounded: bool
    warnings: list[str]
    conflicts: list[str]
    calculation: str | None
    context_pages: list[int]
    cited_pages: list[int]
    extracted: bool | None
    in_context: bool | None
    correct: bool
    citation_precision: float | None
    judge_verdict: str | None = None
    judge_rationale: str | None = None
    failure_stage: str | None = None
    latency_ms: float
    cost_usd: float  # cost of answering, per question
    input_tokens: int
    output_tokens: int
    judge_cost_usd: float = 0.0  # evaluation overhead, reported separately


class RunInfo(BaseModel):
    started_at: str
    document: str
    questions: int
    answer_model: str | None
    answer_profile: str | None
    retrieval_mode: str
    top_k: int
    runs: int
    embedding_model: str
    reranker_model: str


class EvaluationRun(BaseModel):
    info: RunInfo
    coverage: list[CoverageRow] = Field(default_factory=list)
    retrieval: list[RetrievalRow] = Field(default_factory=list)
    results: list[CaseResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # skipped work, early stops
