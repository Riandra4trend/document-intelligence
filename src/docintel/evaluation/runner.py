"""Evaluation runs: ingestion coverage per profile, retrieval ablation per mode, end-to-end answers.

Coverage and retrieval need no model call, so they are free to re-run while tuning; only the answer
stage (and the judge) needs an API key. Answers are run once per *arm*: ``rag`` (the production
path) and ``full`` (every chunk in context, no retrieval), whose difference is what retrieval loses.
Results are written even when a run stops early, so an API failure on question 17 does not throw
away questions 1 to 16.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docintel.config import IngestionProfile, RetrievalMode, provider_for
from docintel.errors import DocIntelError
from docintel.evaluation import metrics
from docintel.evaluation.dataset import EvalCase, load_cases
from docintel.evaluation.judge import Judge
from docintel.evaluation.report import render_report
from docintel.evaluation.results import (
    K_VALUES,
    Arm,
    CaseResult,
    CoverageRow,
    EvaluationRun,
    RetrievalRow,
    RunInfo,
)
from docintel.models import Answer, Chunk, TokenUsage
from docintel.service import DocIntel

_ARM_MODES = {Arm.FULL: RetrievalMode.FULL}  # Arm.RAG uses the configured retrieval mode
_ANSWER_PROFILE_PREFERENCE = (IngestionProfile.VISION, IngestionProfile.OCR, IngestionProfile.TEXT)


@dataclass(frozen=True)
class EvalConfig:
    questions: Path
    pdf: Path
    profiles: Sequence[IngestionProfile]
    modes: Sequence[RetrievalMode]
    arms: Sequence[Arm]
    runs: int = 1
    answers: bool = True
    judge: bool = True
    reingest: bool = False


def run_evaluation(
    base: DocIntel,
    config: EvalConfig,
    out_dir: Path,
    progress: Callable[[str], None] = lambda _: None,
) -> EvaluationRun:
    settings = base.settings
    cases = load_cases(config.questions)
    profiles = list(config.profiles)
    run = EvaluationRun(
        info=RunInfo(
            started_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            document=config.pdf.name,
            questions=len(cases),
            answer_model=None,
            answer_profile=None,
            retrieval_mode=settings.retrieval_mode.value,
            top_k=settings.top_k,
            runs=config.runs,
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
        )
    )
    if IngestionProfile.VISION in profiles and not settings.has_llm_credentials:
        profiles.remove(IngestionProfile.VISION)
        run.notes.append("Vision profile skipped: no API key.")
    try:
        services: dict[IngestionProfile, DocIntel] = {}
        for profile in profiles:
            service = services[profile] = profile_service(base, profile)
            progress(f"Profile '{profile.value}': ingesting and measuring retrieval")
            ensure_ingested(service, config.pdf, profile, force=config.reingest)
            run.coverage.append(coverage(service, profile.value, cases))
            for paraphrased in (False, True):
                run.retrieval += retrieval_ablation(
                    service, profile.value, cases, config.modes, paraphrased=paraphrased
                )
        if config.answers and not settings.has_llm_credentials:
            run.notes.append("Answers not evaluated: no API key.")
        elif config.answers and services:
            profile = next(p for p in _ANSWER_PROFILE_PREFERENCE if p in services)
            run.info.answer_profile, run.info.answer_model = profile.value, settings.answer_model
            judge_ready = settings.has_key(provider_for(settings.judge_model))
            if config.judge and not judge_ready:
                run.notes.append(f"Judge skipped: no API key for {settings.judge_model}.")
            judge = (
                Judge(
                    services[profile].llm, model=settings.judge_model, effort=settings.judge_effort
                )
                if config.judge and judge_ready
                else None
            )
            for arm in config.arms:
                progress(f"Arm '{arm.value}': answering {len(cases)} questions x {config.runs}")
                mode = _ARM_MODES.get(arm, settings.retrieval_mode)
                for result in answer_cases(
                    services[profile], cases, judge=judge, mode=mode, arm=arm, runs=config.runs
                ):
                    run.results.append(result)
    except DocIntelError as exc:
        run.notes.append(f"Run stopped early: {exc}")
    finally:
        write_outputs(run, out_dir)
    return run


def write_outputs(run: EvaluationRun, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(render_report(run), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(run.model_dump(), indent=2), encoding="utf-8")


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
    if not scored:
        return []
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
                cases=len(scored),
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
                    case.id for case in scored if metrics.recall_at_k(case, context[case.id]) < 1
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
    arm: Arm,
    runs: int = 1,
) -> Iterable[CaseResult]:
    """Answer every case ``runs`` times. Sampling cannot be fixed on this API version, so repeated
    runs are how the report shows which verdicts are stable and which flip. Yields as it goes."""
    corpus = service.store.chunks()
    for run in range(1, runs + 1):
        for case in cases:
            answer = service.ask(case.question, mode=mode)
            yield _score(case, answer, corpus=corpus, judge=judge, arm=arm, run=run)


def _score(
    case: EvalCase,
    answer: Answer,
    *,
    corpus: Sequence[Chunk],
    judge: Judge | None,
    arm: Arm,
    run: int,
) -> CaseResult:
    context = [source.chunk for source in answer.sources]
    extracted = metrics.evidence_extracted(case, corpus) if case.needs_evidence else None
    in_context = metrics.recall_at_k(case, context) == 1 if case.needs_evidence else None
    correct = metrics.answer_correct(case, answer)
    verdict, judge_usage = judge.grade(case, answer) if judge else (None, TokenUsage())
    usage = answer.usage
    return CaseResult(
        id=case.id,
        arm=arm.value,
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
            extracted=extracted is not False,
            in_context=in_context is not False,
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
