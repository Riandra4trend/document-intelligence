"""The evaluation harness end to end, with the model replaced by a scripted fake."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from docintel.cli import app
from docintel.config import IngestionProfile, RetrievalMode, Settings
from docintel.errors import LLMError
from docintel.evaluation.judge import JudgeVerdict
from docintel.evaluation.results import Arm
from docintel.evaluation.runner import EvalConfig, run_evaluation
from docintel.generation.prompts import CitedQuote, DraftAnswer
from docintel.service import DocIntel
from tests.fakes import FakeLLM, HashingEmbedder, ReverseReranker

pytestmark = pytest.mark.integration

QUESTIONS = Path(__file__).parents[1] / "eval" / "questions.yaml"


def _cite_first_source(request: str) -> DraftAnswer:
    match = re.search(r'<source id="(S\d+)"[^>]*>\n(.+)', request)
    assert match
    return DraftAnswer(
        status="answered",
        answer=f"See the report [{match.group(1)}].",
        citations=[CitedQuote(source_id=match.group(1), quote=match.group(2)[:60])],
        conflicts=[],
        calculation="",
    )


def _service(tmp_path: Path, llm: FakeLLM) -> DocIntel:
    settings = Settings(home=tmp_path / "home", anthropic_api_key="test-key", _env_file=None)  # type: ignore[call-arg]
    return DocIntel(settings, llm=llm, embedder=HashingEmbedder(), reranker=ReverseReranker())


def _config(report_pdf: Path) -> EvalConfig:
    return EvalConfig(
        questions=QUESTIONS,
        pdf=report_pdf,
        profiles=[IngestionProfile.TEXT],
        modes=[RetrievalMode.BM25, RetrievalMode.HYBRID],
        arms=[Arm.RAG],
    )


def test_full_run_scores_every_question_and_writes_the_report(
    tmp_path: Path, report_pdf: Path
) -> None:
    llm = FakeLLM(
        {
            DraftAnswer: _cite_first_source,
            JudgeVerdict: lambda _: JudgeVerdict(verdict="incorrect", rationale="scripted"),
        }
    )
    run = run_evaluation(_service(tmp_path, llm), _config(report_pdf), tmp_path / "out")
    assert len(run.results) == 20 and run.notes == []
    assert run.info.answer_profile == "text"
    assert [row.questions for row in run.retrieval] == [
        "original",
        "original",
        "paraphrased",
        "paraphrased",
    ]
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "## 3. Answer quality" in report and "LLM judge: correct" in report
    saved = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert len(saved["results"]) == 20


def test_a_failing_model_keeps_the_partial_results(tmp_path: Path, report_pdf: Path) -> None:
    calls = {"n": 0}

    def flaky(request: str) -> DraftAnswer:
        calls["n"] += 1
        if calls["n"] == 3:
            raise LLMError("rate limited")
        return _cite_first_source(request)

    config = replace(_config(report_pdf), judge=False)
    run = run_evaluation(
        _service(tmp_path, FakeLLM({DraftAnswer: flaky})), config, tmp_path / "out"
    )
    assert len(run.results) == 2
    assert run.notes == ["Run stopped early: rate limited"]
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Run stopped early" in report
    assert "LLM judge" not in report  # no judge ran, so no judge numbers are invented


def test_invalid_options_fail_before_any_work(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["eval", "--arms", "rag,ful", "--out", str(tmp_path)])
    assert result.exit_code == 2
    assert "choose from rag, full" in result.output
    assert not (tmp_path / "report.md").exists()
