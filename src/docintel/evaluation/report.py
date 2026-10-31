"""Markdown rendering of an evaluation run."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence

from docintel.evaluation.results import (
    K_VALUES,
    CaseResult,
    CoverageRow,
    EvaluationRun,
    RetrievalRow,
    RunInfo,
)

_CATEGORY_ORDER = (
    "prose",
    "table",
    "chart",
    "infographic",
    "diagram",
    "scanned",
    "conflict",
    "calculation",
    "partial",
    "multi_hop",
    "unanswerable",
)
_ARM_TITLES = {"rag": "RAG (production)", "full": "Full document in context"}
_Metric = tuple[str, Callable[[list[CaseResult]], str]]


def render_report(run: EvaluationRun) -> str:
    sections = [
        _header(run.info),
        _coverage_table(run.coverage),
        _retrieval_table(run.retrieval, run.info.top_k),
    ]
    if run.results:
        sections += [
            _answer_summary(run.results, run.info.runs),
            _case_table(run.results),
            _failures(run.results),
        ]
    else:
        sections.append("## 3. Answer quality\n\nNot run in this report (see notes).")
    if run.notes:
        sections.append("## Notes\n\n" + "\n".join(f"- {note}" for note in run.notes))
    return "\n\n".join(sections) + "\n"


def _header(info: RunInfo) -> str:
    answering = (
        f"Answer model: `{info.answer_model}` on the `{info.answer_profile}` index"
        if info.answer_model
        else "Answers: not run"
    )
    return (
        "# Evaluation results\n\n"
        f"Generated {info.started_at} by `docintel eval` · document: {info.document} · "
        f"{info.questions} questions  \n"
        f"{answering} · retrieval: `{info.retrieval_mode}`, top-{info.top_k} plus table siblings, "
        f"tables beside prose and errata · runs per arm: {info.runs} · "
        f"embeddings: `{info.embedding_model}` · reranker: `{info.reranker_model}`"
    )


def _coverage_table(rows: Sequence[CoverageRow]) -> str:
    categories = [c for c in _CATEGORY_ORDER if any(c in row.by_category for row in rows)]
    lines = [
        "## 1. Ingestion coverage",
        "",
        "Is the evidence each question needs present, whole, in at least one extracted chunk? "
        "No model call involved; a miss here means no later stage could have answered correctly.",
        "",
        "| Profile | " + " | ".join(categories) + " | **All** |",
        "|---|" + "---|" * (len(categories) + 1),
    ]
    for row in rows:
        cells = [_fraction(*row.by_category.get(category, (0, 0))) for category in categories]
        overall = _fraction(*row.overall)
        lines.append(f"| {row.profile} | " + " | ".join(cells) + f" | **{overall}** |")
    return "\n".join(lines)


def _retrieval_table(rows: Sequence[RetrievalRow], top_k: int) -> str:
    header_k = " | ".join(f"Hit@{k}" for k in K_VALUES)
    lines = [
        "## 2. Retrieval",
        "",
        "Evidence is matched at chunk level (the right page with the wrong passage earns nothing). "
        "Hit@k: a chunk holding evidence is among the top k. MRR: reciprocal rank of the first such "
        f"chunk. Context recall: share of all evidence groups in what the model sees (top-{top_k} "
        "plus the deterministic additions). *Paraphrased* rows ask the questions that have a "
        "paraphrase in an analyst's own words, avoiding the report's vocabulary.",
        "",
        f"| Profile | Questions (n) | Mode | {header_k} | MRR | Context recall | p50 latency "
        "| Missing from context |",
        "|---|---|---|" + "---|" * (len(K_VALUES) + 4),
    ]
    for row in rows:
        hits = " | ".join(f"{row.hit_at[k]:.2f}" for k in K_VALUES)
        lines.append(
            f"| {row.profile} | {row.questions} ({row.cases}) | {row.mode} | {hits} | {row.mrr:.2f} "
            f"| {row.context_recall:.2f} | {row.p50_latency_ms:.0f} ms | "
            f"{', '.join(row.misses) or '-'} |"
        )
    return "\n".join(lines)


def _answer_summary(results: Sequence[CaseResult], runs: int) -> str:
    arms = list(dict.fromkeys(result.arm for result in results))
    metrics: list[_Metric] = [
        (
            "Correct, deterministic check (answerable)",
            lambda rs: _per_run(rs, runs, _answerable, lambda r: r.correct),
        ),
        (
            "Correct refusal or partial answer, nothing invented (should not answer)",
            lambda rs: _per_run(rs, runs, _should_not_answer, lambda r: r.correct),
        ),
    ]
    if any(result.judge_verdict for result in results):
        metrics += [
            (
                "LLM judge: correct (all questions)",
                lambda rs: _per_run(rs, runs, _all, lambda r: r.judge_verdict == "correct"),
            ),
            (
                "Judge agrees with deterministic check",
                lambda rs: _per_run(
                    rs, runs, _all, lambda r: (r.judge_verdict == "correct") == r.correct
                ),
            ),
        ]
    metrics += [
        (
            "Grounded: every citation and number verified",
            lambda rs: _per_run(rs, runs, _all, lambda r: r.grounded),
        ),
        ("Citation page precision", _citation_precision),
        ("Latency per question, p50 / p95", _latency),
        ("Cost per question, mean", lambda rs: f"${statistics.fmean(r.cost_usd for r in rs):.4f}"),
        ("Tokens per question, mean in / out", _tokens),
    ]
    header = "| Metric | " + " | ".join(_ARM_TITLES.get(arm, arm) for arm in arms) + " |"
    lines = [
        "## 3. Answer quality",
        "",
        f"Counts are means over {runs} run(s), with the min-max range in brackets: sampling cannot "
        "be fixed on this API version, so repeated runs show which results are stable.",
        "",
        header,
        "|---|" + "---|" * len(arms),
    ]
    for label, render in metrics:
        cells = [render([r for r in results if r.arm == arm]) for arm in arms]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    flips = _flips(results)
    if flips:
        lines += ["", "Verdicts that changed between runs: " + ", ".join(flips) + "."]
    return "\n".join(lines)


def _case_table(results: Sequence[CaseResult]) -> str:
    arms = list(dict.fromkeys(result.arm for result in results))
    by_case: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        by_case[result.id].append(result)
    arm_headers = " | ".join(f"{arm}: correct" for arm in arms)
    lines = [
        "## 4. Per-question results",
        "",
        f"Status, judge, grounding and pages are from the first `{arms[0]}` run.",
        "",
        f"| id | type | expected | status | {arm_headers} | judge | grounded | context pages "
        "| cited pages |",
        "|---|---|---|---|" + "---|" * len(arms) + "---|---|---|---|",
    ]
    for case_id, case_results in by_case.items():
        first = next(r for r in case_results if r.arm == arms[0])
        per_arm = " | ".join(
            _correct_runs([r for r in case_results if r.arm == arm]) for arm in arms
        )
        lines.append(
            f"| {case_id} | {first.category} | {'/'.join(first.accept_status)} | {first.status} "
            f"| {per_arm} | {first.judge_verdict or '-'} | {'yes' if first.grounded else 'no'} "
            f"| {_pages(first.context_pages)} | {_pages(first.cited_pages)} |"
        )
    return "\n".join(lines)


def _failures(results: Sequence[CaseResult]) -> str:
    primary = results[0].arm
    failed: dict[str, CaseResult] = {}
    for result in results:
        if result.arm == primary and not result.correct and result.id not in failed:
            failed[result.id] = result
    title = f"## 5. Failures (`{primary}` arm, automatic attribution)"
    if not failed:
        return f"{title}\n\nNone in this run."
    blocks = [title]
    for result in failed.values():
        blocks.append(
            f"**{result.id}** ({result.category}) - stage: `{result.failure_stage}` "
            f"(run {result.run})  \n"
            f"Q: {result.question}  \n"
            f"Expected ({'/'.join(result.accept_status)}): {result.expected_answer}  \n"
            f"Got ({result.status}): {result.answer}  \n"
            f"Judge: {result.judge_rationale or '-'}  \n"
            f"Verifier warnings: {'; '.join(result.warnings) or 'none'}"
        )
    return "\n\n".join(blocks)


def _answerable(result: CaseResult) -> bool:
    return "answered" in result.accept_status


def _should_not_answer(result: CaseResult) -> bool:
    return "answered" not in result.accept_status


def _all(_: CaseResult) -> bool:
    return True


def _per_run(
    results: Sequence[CaseResult],
    runs: int,
    scope: Callable[[CaseResult], bool],
    passed: Callable[[CaseResult], bool],
) -> str:
    in_scope = [r for r in results if scope(r)]
    if not in_scope:
        return "-"
    completed = sorted({r.run for r in in_scope})
    totals = [sum(passed(r) for r in in_scope if r.run == run) for run in completed]
    size = len([r for r in in_scope if r.run == completed[0]])
    if len(completed) == 1:
        return f"{totals[0]}/{size}"
    return f"{statistics.fmean(totals):.1f}/{size} [{min(totals)}-{max(totals)}]"


def _citation_precision(results: list[CaseResult]) -> str:
    values = [r.citation_precision for r in results if r.citation_precision is not None]
    return f"{statistics.fmean(values):.2f}" if values else "-"


def _latency(results: list[CaseResult]) -> str:
    latencies = sorted(r.latency_ms for r in results)
    p95 = latencies[max(0, round(0.95 * len(latencies)) - 1)]
    return f"{statistics.median(latencies) / 1000:.1f} s / {p95 / 1000:.1f} s"


def _tokens(results: list[CaseResult]) -> str:
    return (
        f"{statistics.fmean(r.input_tokens for r in results):,.0f} / "
        f"{statistics.fmean(r.output_tokens for r in results):,.0f}"
    )


def _flips(results: Sequence[CaseResult]) -> list[str]:
    outcomes: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for result in results:
        outcomes[(result.arm, result.id)].add(result.correct)
    return [f"{case_id} ({arm})" for (arm, case_id), seen in outcomes.items() if len(seen) > 1]


def _correct_runs(results: Sequence[CaseResult]) -> str:
    if not results:
        return "-"
    correct = sum(result.correct for result in results)
    if len(results) == 1:
        return "✅" if correct else "❌"
    return f"{correct}/{len(results)}"


def _fraction(found: int, total: int) -> str:
    return f"{found}/{total}" if total else "-"


def _pages(pages: Sequence[int]) -> str:
    return ", ".join(str(page) for page in pages) or "-"
