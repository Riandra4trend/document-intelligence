"""Guards for things that are easy to break silently: evaluation answers leaking into prompts,
and configuration edge cases."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from docintel.chunking import build_chunks
from docintel.config import IngestionProfile, Settings
from docintel.evaluation.dataset import load_cases
from docintel.generation.prompts import ANSWER_SYSTEM_PROMPT, DraftAnswer
from docintel.ingestion.transcription import VISION_SYSTEM_PROMPT, FigureTranscription
from docintel.models import ContentKind, Element, ExtractionMethod

EVAL_SET = Path(__file__).parents[1] / "eval" / "questions.yaml"
_SIGNIFICANT_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{3,}")
_REPORT_NAMES = (
    "Kirana",
    "Lat Krabang",
    "Cikarang",
    "Cibitung",
    "Hat Yai",
    "Chiang Mai",
    "Surabaya",
)


def _prompt_text() -> str:
    return "\n".join(
        [
            ANSWER_SYSTEM_PROMPT,
            VISION_SYSTEM_PROMPT,
            str(DraftAnswer.model_json_schema()),
            str(FigureTranscription.model_json_schema()),
        ]
    )


def test_prompts_contain_no_evaluation_answers_or_report_names() -> None:
    prompts = _prompt_text()
    for case in load_cases(EVAL_SET):
        facts = [
            case.expected_answer,
            *case.key_facts,
            *(token for group in case.evidence for token in group),
        ]
        for number in {match for fact in facts for match in _SIGNIFICANT_NUMBER.findall(fact)}:
            if number in {"2024", "2025", "2026"}:
                continue  # years are generic
            assert number not in prompts, f"{case.id}: {number} appears in a prompt"
    for name in _REPORT_NAMES:
        assert name not in prompts


def test_blank_api_key_means_no_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")  # as copied from .env.example
    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    assert not settings.has_llm_credentials
    assert settings.resolve_profile() is IngestionProfile.OCR


def test_oversized_ocr_transcript_is_chunked_not_dropped() -> None:
    rows = [
        f"Row {i} | per item | {i}.00" for i in range(600)
    ]  # OCR joins rows with single newlines
    element = Element(
        element_id="e1",
        doc_id="doc",
        page=13,
        kind=ContentKind.SCANNED_PAGE,
        method=ExtractionMethod.OCR,
        text="\n".join(rows),
    )
    chunks = build_chunks([element], doc_title="Doc", target_tokens=350)
    assert len(chunks) > 1
    joined = "\n".join(chunk.text for chunk in chunks)
    assert all(row in joined for row in rows)
