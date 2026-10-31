"""Command-line interface: ``docintel ingest | docs | ask | chat | serve | eval | delete``."""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from docintel.config import IngestionProfile, RetrievalMode, Settings
from docintel.evaluation.dataset import load_cases
from docintel.evaluation.judge import Judge
from docintel.evaluation.report import RunInfo, render_report
from docintel.evaluation.runner import (
    CaseResult,
    answer_cases,
    coverage,
    ensure_ingested,
    profile_service,
    retrieval_ablation,
)
from docintel.ingestion import IngestionError
from docintel.llm import LLMError
from docintel.models import (
    Answer,
    AnswerStatus,
    ConversationTurn,
    ExtractionMethod,
    RetrievedChunk,
)
from docintel.service import ConfigurationError, DocIntel
from docintel.store import DocumentNotFoundError

app = typer.Typer(help="Grounded question answering over PDF reports.", no_args_is_help=True)
console = Console()
T = TypeVar("T")

_STATUS_STYLE = {
    AnswerStatus.ANSWERED: ("Answered", "green"),
    AnswerStatus.PARTIAL: ("Partially answered", "yellow"),
    AnswerStatus.NOT_FOUND: ("Not in the documents", "cyan"),
}
_DEFAULT_PDF = Path("data/Kirana_Logistics_Annual_Report_2025.pdf")
_DEFAULT_QUESTIONS = Path("eval/questions.yaml")
_EXPECTED_ERRORS = (ConfigurationError, IngestionError, LLMError, DocumentNotFoundError, ValueError)
_METHOD_NOTE = {  # how cited text was obtained, said plainly for a business reader
    ExtractionMethod.VISION: "read from the image by a vision model",
    ExtractionMethod.OCR: "machine-read by OCR",
}


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows pipes default to a legacy code page
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def ingest(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF to ingest.")],
    profile: Annotated[
        IngestionProfile | None, typer.Option(help="Extraction profile (default: auto).")
    ] = None,
) -> None:
    """Extract, chunk and index a PDF. Re-ingesting the same file replaces it."""
    service = DocIntel(Settings())
    with console.status(f"Ingesting {pdf.name} ..."):
        record = _run(lambda: service.ingest(pdf, profile=profile))
    console.print(f"[green]Ingested[/] {record.title} [dim]({record.doc_id})[/]")
    console.print(f"  {record.page_count} pages · profile {record.profile}")
    _print_page_report(service, record.doc_id, record.page_count)
    if record.usage.cost_usd:
        console.print(f"  vision transcription cost: ${record.usage.cost_usd:.4f}")
    for warning in record.warnings:
        console.print(f"  [yellow]![/] {escape(warning)}")


@app.command()
def docs() -> None:
    """List ingested documents."""
    records = DocIntel(Settings()).documents()
    if not records:
        console.print("No documents yet. Run [bold]docintel ingest <file.pdf>[/].")
        return
    table = Table("doc_id", "title", "pages", "profile", "elements", "ingested (UTC)")
    for record in records:
        counts = ", ".join(f"{n} {kind}" for kind, n in sorted(record.element_counts.items()))
        table.add_row(
            record.doc_id,
            record.title,
            str(record.page_count),
            record.profile,
            counts,
            record.ingested_at.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question in plain language.")],
    doc: Annotated[list[str] | None, typer.Option(help="Restrict to these doc_ids.")] = None,
    mode: Annotated[RetrievalMode | None, typer.Option(help="Override the retrieval mode.")] = None,
    no_llm: Annotated[
        bool, typer.Option("--no-llm", help="Show the retrieved passages only (no model call).")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full answer as JSON.")] = False,
) -> None:
    """Answer one question with cited, verified sources."""
    service = DocIntel(Settings())
    if no_llm:
        _print_passages(_run(lambda: service.context(question, mode=mode, doc_ids=doc)))
        return
    with console.status("Thinking ..."):
        answer = _run(lambda: service.ask(question, doc_ids=doc, mode=mode))
    if as_json:
        print(answer.model_dump_json(indent=2))
    else:
        _print_answer(answer)


@app.command()
def chat(
    doc: Annotated[list[str] | None, typer.Option(help="Restrict to these doc_ids.")] = None,
) -> None:
    """Interactive session with follow-up questions. Empty line or Ctrl+C to exit."""
    service = DocIntel(Settings())
    history: list[ConversationTurn] = []
    console.print("[dim]Ask about the ingested reports. Follow-ups like 'and in 2024?' work.[/]")
    while True:
        try:
            question = console.input("[bold]> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        try:
            with console.status("Thinking ..."):
                answer = service.ask(question, history=history, doc_ids=doc)
        except _EXPECTED_ERRORS as exc:
            console.print(f"[red]Error:[/] {escape(str(exc))}")
            continue
        _print_answer(answer)
        history.append(ConversationTurn(question=question, answer=answer.text))


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Start the HTTP API and web UI."""
    import uvicorn

    from docintel.api import create_app

    console.print(f"Open [bold]http://{host}:{port}[/] (API docs at /docs)")
    uvicorn.run(create_app(), host=host, port=port)


@app.command(name="eval")
def evaluate(
    questions: Annotated[Path, typer.Option(exists=True)] = _DEFAULT_QUESTIONS,
    pdf: Annotated[Path, typer.Option(exists=True)] = _DEFAULT_PDF,
    profiles: Annotated[
        str, typer.Option(help="Comma-separated ingestion profiles.")
    ] = "text,ocr,vision",
    modes: Annotated[str, typer.Option(help="Comma-separated retrieval modes.")] = ",".join(
        mode.value for mode in RetrievalMode if mode is not RetrievalMode.FULL
    ),
    arms: Annotated[
        str, typer.Option(help="Answer arms: rag (production) and/or full (no retrieval).")
    ] = "rag,full",
    runs: Annotated[int, typer.Option(min=1, help="Repeat answering to expose instability.")] = 1,
    retrieval_only: Annotated[
        bool, typer.Option(help="Skip answers and judging (no API calls).")
    ] = False,
    judge: Annotated[bool, typer.Option(help="Grade answers with an LLM judge too.")] = True,
    reingest: Annotated[bool, typer.Option(help="Re-ingest even if already indexed.")] = False,
    out: Annotated[Path, typer.Option(help="Output folder.")] = Path("eval/results"),
) -> None:
    """Measure ingestion coverage, retrieval and answer quality; write a Markdown report."""
    settings = Settings()
    base = DocIntel(settings)
    cases = load_cases(questions)
    wanted = [IngestionProfile(name.strip()) for name in profiles.split(",") if name.strip()]
    if IngestionProfile.VISION in wanted and not settings.has_llm_credentials:
        console.print("[yellow]No API key: skipping the vision profile.[/]")
        wanted.remove(IngestionProfile.VISION)
    retrieval_modes = [RetrievalMode(name.strip()) for name in modes.split(",") if name.strip()]

    coverage_rows, retrieval_rows, services = [], [], {}
    for profile in wanted:
        service = profile_service(base, profile)
        with console.status(f"Ingesting with profile '{profile.value}' ..."):
            _run(partial(ensure_ingested, service, pdf, profile, force=reingest))
        services[profile] = service
        coverage_rows.append(coverage(service, profile.value, cases))
        with console.status(f"Retrieval ablation for '{profile.value}' ..."):
            for paraphrased in (False, True):
                retrieval_rows += retrieval_ablation(
                    service, profile.value, cases, retrieval_modes, paraphrased=paraphrased
                )
        console.print(f"[green]✓[/] profile {profile.value}: coverage and retrieval measured")

    results: list[CaseResult] = []
    best = next(
        (services[p] for p in (IngestionProfile.VISION, IngestionProfile.OCR) if p in services),
        None,
    )
    if not retrieval_only and best is not None and settings.has_llm_credentials:
        grader = (
            Judge(best.llm, model=settings.judge_model, effort=settings.judge_effort)
            if judge
            else None
        )
        arm_modes = {"rag": settings.retrieval_mode, "full": RetrievalMode.FULL}
        for arm in (name.strip() for name in arms.split(",") if name.strip()):
            with console.status(f"Arm '{arm}': answering {len(cases)} questions x {runs} ..."):
                results += _run(
                    partial(
                        answer_cases,
                        best,
                        cases,
                        judge=grader,
                        mode=arm_modes[arm],
                        arm=arm,
                        runs=runs,
                    )
                )
            console.print(f"[green]✓[/] arm {arm}: answers scored")

    info = RunInfo(
        started_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        document=pdf.name,
        questions=len(cases),
        answer_model=settings.answer_model if results else None,
        retrieval_mode=settings.retrieval_mode.value,
        top_k=settings.top_k,
        runs=runs,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
    )
    out.mkdir(parents=True, exist_ok=True)
    report = render_report(info, coverage_rows, retrieval_rows, results)
    (out / "report.md").write_text(report, encoding="utf-8")
    raw = {
        "info": info.model_dump(),
        "coverage": [row.model_dump() for row in coverage_rows],
        "retrieval": [row.model_dump() for row in retrieval_rows],
        "cases": [case.model_dump() for case in results],
    }
    (out / "results.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    console.print(f"Report written to [bold]{out / 'report.md'}[/]")


@app.command()
def delete(doc_id: Annotated[str, typer.Argument(help="doc_id from `docintel docs`.")]) -> None:
    """Remove an ingested document and its index."""
    _run(lambda: DocIntel(Settings()).delete(doc_id))
    console.print(f"Deleted {doc_id}")


def _print_answer(answer: Answer) -> None:
    label, color = _STATUS_STYLE[answer.status]
    verified = "[green]citations verified[/]" if answer.grounded else "[red]check citations[/]"
    console.print(
        Panel(escape(answer.text), title=f"[{color}]{label}[/] · {verified}", expand=False)
    )
    if answer.calculation:
        console.print(f"[dim]Calculation:[/] {escape(answer.calculation)}")
    for conflict in answer.conflicts:
        console.print(f"[yellow]Conflict:[/] {escape(conflict.summary)}")
    for citation in answer.citations:
        mark = "[green]✓[/]" if citation.verified else "[red]✗[/]"
        where = f"{citation.doc_title}, p.{citation.page}"
        where += f" · {citation.label}" if citation.label else ""
        where += f" ({_METHOD_NOTE[citation.method]})" if citation.method in _METHOD_NOTE else ""
        quote = f' "{citation.quote}"' if citation.quote else ""
        console.print(f"  {mark} [{citation.source_id}] {escape(where)}[dim]{escape(quote)}[/]")
    for warning in answer.warnings:
        console.print(f"  [yellow]![/] {escape(warning)}")
    timing = answer.timings_ms.get("total", 0) / 1000
    console.print(f"[dim]{timing:.1f} s · ${answer.usage.cost_usd:.4f} · {answer.model}[/]")


def _print_page_report(service: DocIntel, doc_id: str, page_count: int) -> None:
    """What was extracted from each page and how: pages with nothing extracted stand out."""
    contents: dict[int, Counter[str]] = defaultdict(Counter)
    methods: dict[int, set[str]] = defaultdict(set)
    for element in service.store.elements(doc_id):
        contents[element.page][element.kind.value.replace("_", " ")] += 1
        methods[element.page].add(element.method.value.replace("_", " "))
    table = Table("page", "content", "extracted with")
    for page in range(1, page_count + 1):
        content = ", ".join(f"{n} {kind}" for kind, n in sorted(contents[page].items()))
        table.add_row(str(page), content or "[red]nothing[/]", ", ".join(sorted(methods[page])))
    console.print(table)


def _print_passages(passages: list[RetrievedChunk]) -> None:
    console.print("[yellow]No generated answer (--no-llm): the passages retrieval would send.[/]")
    for passage in passages:
        chunk = passage.chunk
        where = f"{chunk.doc_title}, p.{chunk.page}" + (f" · {chunk.label}" if chunk.label else "")
        body = chunk.text if len(chunk.text) <= 600 else chunk.text[:600] + " ..."
        console.print(
            Panel(escape(body), title=f"[{passage.source_id}] {escape(where)}", expand=False)
        )


def _run(action: Callable[[], T]) -> T:
    """Turn expected failures into one readable line and a non-zero exit code, not a traceback."""
    try:
        return action()
    except _EXPECTED_ERRORS as exc:
        console.print(f"[red]Error:[/] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
