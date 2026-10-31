"""End to end through the service and the HTTP API, with the model replaced by a scripted fake."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docintel.api import create_app
from docintel.config import IngestionProfile, Settings
from docintel.generation.prompts import CitedQuote, DraftAnswer, StandaloneQuestion
from docintel.models import AnswerStatus, ConversationTurn
from docintel.service import DocIntel
from tests.fakes import FakeLLM, HashingEmbedder, ReverseReranker

pytestmark = pytest.mark.integration


def _cite_first_source(request: str) -> DraftAnswer:
    """Answer by quoting the first line of the first source verbatim, as a well-behaved model would."""
    match = re.search(r'<source id="(S\d+)"[^>]*>\n(.+)', request)
    assert match, "request has no sources"
    source_id, first_line = match.group(1), match.group(2)
    quote = first_line[:60]
    return DraftAnswer(
        status="answered",
        answer=f"See the report [{source_id}].",
        citations=[CitedQuote(source_id=source_id, quote=quote)],
        conflicts=[],
        calculation="",
    )


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory, report_pdf: Path) -> Iterator[DocIntel]:
    llm = FakeLLM(
        {
            DraftAnswer: _cite_first_source,
            StandaloneQuestion: lambda _: StandaloneQuestion(question="What was EBITDA in 2024?"),
        }
    )
    settings = Settings(home=tmp_path_factory.mktemp("home"), _env_file=None)  # type: ignore[call-arg]
    docintel = DocIntel(settings, llm=llm, embedder=HashingEmbedder(), reranker=ReverseReranker())
    docintel.ingest(report_pdf, profile=IngestionProfile.TEXT)
    yield docintel


def test_ask_returns_a_verified_cited_answer_and_writes_the_audit_log(service: DocIntel) -> None:
    answer = service.ask("What was EBITDA in 2024?")
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.grounded and answer.citations[0].verified
    assert answer.sources and answer.timings_ms["total"] > 0
    log = (service.settings.home / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(log[-1])
    assert record["question"] == "What was EBITDA in 2024?"
    assert record["citations"][0]["verified"] is True


def test_follow_up_questions_are_rewritten_before_retrieval(service: DocIntel) -> None:
    history = [ConversationTurn(question="What was EBITDA in 2025?", answer="THB 1,347 million.")]
    answer = service.ask("And the year before?", history=history)
    assert answer.question == "And the year before?"
    assert answer.search_query == "What was EBITDA in 2024?"


def test_reingesting_the_same_file_under_another_name_replaces_it(
    service: DocIntel, tmp_path: Path, report_pdf: Path
) -> None:
    renamed = tmp_path / "renamed_copy.pdf"
    renamed.write_bytes(report_pdf.read_bytes())
    service.ingest(renamed, profile=IngestionProfile.TEXT)
    assert [record.source_filename for record in service.documents()] == ["renamed_copy.pdf"]


def test_http_api(service: DocIntel) -> None:
    client = TestClient(create_app(service))
    assert client.get("/healthz").json()["documents"] == 1
    doc_id = client.get("/api/documents").json()[0]["doc_id"]

    asked = client.post("/api/ask", json={"question": "What was EBITDA in 2024?"})
    assert asked.status_code == 200 and asked.json()["status"] == "answered"

    page = client.get(f"/api/documents/{doc_id}/pages/4.png")
    assert page.status_code == 200 and page.headers["content-type"] == "image/png"
    assert client.get(f"/api/documents/{doc_id}/pages/99.png").status_code == 400
    assert client.get("/api/documents/no-such-doc/pages/1.png").status_code == 404

    rejected = client.post(
        "/api/documents", files={"file": ("notes.pdf", b"hello", "application/pdf")}
    )
    assert rejected.status_code == 415
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert "Report Q&amp;A" in client.get("/").text
