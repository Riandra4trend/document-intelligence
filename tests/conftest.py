"""Shared fixtures."""

from pathlib import Path

import pytest

from tests.fakes import REPORT_PDF


@pytest.fixture(scope="session")
def report_pdf() -> Path:
    if not REPORT_PDF.exists():
        pytest.skip("sample report not present")
    return REPORT_PDF


_PROVIDER_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DOCINTEL_LLM_PROVIDER",
    "DOCINTEL_ANSWER_MODEL",
    "DOCINTEL_VISION_MODEL",
    "DOCINTEL_JUDGE_MODEL",
)


@pytest.fixture(autouse=True)
def _no_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys or model overrides in the developer's shell must not change what the tests see."""
    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
