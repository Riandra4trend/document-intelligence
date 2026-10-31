"""Shared fixtures."""

from pathlib import Path

import pytest

from tests.fakes import REPORT_PDF


@pytest.fixture(scope="session")
def report_pdf() -> Path:
    if not REPORT_PDF.exists():
        pytest.skip("sample report not present")
    return REPORT_PDF
