"""Evaluation runs: ingestion coverage per profile, retrieval ablation per mode, end-to-end answers.

Coverage and retrieval need no model call, so they are free to re-run while tuning; only the answer
stage (and the judge) needs an API key. Answers are run once per *arm*: ``rag`` (the production
path) and ``full`` (every chunk in context, no retrieval), whose difference is what retrieval loses.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel

from docintel.config import IngestionProfile, RetrievalMode
from docintel.evaluation import metrics
from docintel.evaluation.dataset import EvalCase
from docintel.evaluation.judge import Judge
from docintel.models import Answer, Chunk, TokenUsage
from docintel.service import DocIntel

K_VALUES = (1, 3, 6, 10)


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


def profile_service(base: DocIntel, profile: IngestionProfile) -> DocIntel:
    """A service whose index lives in its own folder, so profiles never overwrite each other."""
    return base.with_home(base.settings.home / "eval" / profile.value)


def ensure_ingested(
    service: DocIntel, pdf: Path, profile: IngestionProfile, *, force: bool
) -> None:
    current = [record for record in service.documents() if record.source_filename == pdf.name]
    if current and not force:
        return
    service.ingest(pdf, profile=profile)


def coverage(service: DocIntel, profile: str, cases: Sequence[EvalCase]) -> CoverageRow:
    corpus = service.store.chunks()
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case in cases:
        if case.needs_evidence:
            counts[case.category][0] += metrics.evidence_extracted(case, corpus)
            counts[case.category][1] += 1
    return CoverageRow(
        profile=profile, by_category={key: (found, total) for key, (found, total) in counts.items()}
    )


def retrieval_ablation(
    service: DocIntel,
    profile: str,
    cases: Sequence[EvalCase],
    modes: Sequence[RetrievalMode],
    *,
    paraphrased: bool = False,
) -> list[RetrievalRow]:
    scored = [
        case for case in cases if case.needs_evidence and (case.paraphrase or not paraphrased)
    ]
    for mode in modes:
        service.retrieve("warm-up", mode=mode)  # load models outside the timings
    rows = []
    for mode in modes:
        latencies: list[float] = []
        ranked: dict[str, list[Chunk]] = {}
        context: dict[str, list[Chunk]] = {}
        for case in scored:
            query = case.paraphrase if paraphrased and case.paraphrase else case.question
            started = time.perf_counter()
            ranked[case.id] = [hit.chunk for hit in service.retrieve(query, mode=mode, top_k=10)]
            latencies.append((time.perf_counter() - started) * 1000)
            context[case.id] = [hit.chunk for hit in service.context(query, mode=mode)]
        rows.append(
            RetrievalRow(
                profile=profile,
                mode=mode.value,
                questions="paraphrased" if paraphrased else "original",
                hit_at={
                    k: _mean(metrics.hit_at_k(case, ranked[case.id], k) for case in scored)
                    for k in K_VALUES
                },
                mrr=_mean(metrics.reciprocal_rank(case, ranked[case.id]) for case in scored),
                context_recall=_mean(
                    metrics.recall_at_k(case, context[case.id]) for case in scored
                ),
                p50_latency_ms=statistics.median(latencies),
                misses=[
                    c.id
                    for c in scored
                    if not metrics.hit_at_k(c, context[c.id], len(context[c.id]))
                ],
            )
        )
    return rows


def answer_cases(
    service: DocIntel,
    cases: Sequence[EvalCase],
    *,
    judge: Judge | None,
    mode: RetrievalMode,
    arm: str,
    runs: int = 1,
) -> list[CaseResult]:
    """Answer every case ``runs`` times. Sampling cannot be fixed on this API version, so repeated
    runs are how the report shows which verdicts are stable and which flip."""
    corpus = service.store.chunks()
    results = []
    for run in range(1, runs + 1):
        for case in cases:
            answer = service.ask(case.question, mode=mode)
            results.append(_score(case, answer, corpus=corpus, judge=judge, arm=arm, run=run))
    return results


def _score(
    case: EvalCase,
    answer: Answer,
    *,
    corpus: Sequence[Chunk],
    judge: Judge | None,
    arm: str,
    run: int,
) -> CaseResult:
    context = [source.chunk for source in answer.sources]
    extracted = metrics.evidence_extracted(case, corpus) if case.needs_evidence else None
    in_context = metrics.hit_at_k(case, context, len(context)) if case.needs_evidence else None
    correct = metrics.answer_correct(case, answer)
    verdict, judge_usage = judge.grade(case, answer) if judge else (None, TokenUsage())
    usage = answer.usage
    return CaseResult(
        id=case.id,
        arm=arm,
        run=run,
        category=case.category,
        question=case.question,
        expected_answer=case.expected_answer,
        accept_status=[status.value for status in case.accept_status],
        status=answer.status.value,
        answer=answer.text,
        grounded=answer.grounded,
        warnings=answer.warnings,
        conflicts=[conflict.summary for conflict in answer.conflicts],
        calculation=answer.calculation,
        context_pages=sorted({chunk.page for chunk in context}),
        cited_pages=sorted({citation.page for citation in answer.citations}),
        extracted=extracted,
        in_context=in_context,
        correct=correct,
        citation_precision=metrics.citation_page_precision(case, answer),
        judge_verdict=verdict.verdict if verdict else None,
        judge_rationale=verdict.rationale if verdict else None,
        failure_stage=metrics.failure_stage(
            case,
            answer,
            extracted=bool(extracted) or not case.needs_evidence,
            in_context=bool(in_context) or not case.needs_evidence,
            correct=correct,
        ),
        latency_ms=answer.timings_ms.get("total", 0.0),
        cost_usd=usage.cost_usd,
        input_tokens=usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        judge_cost_usd=judge_usage.cost_usd,
    )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
