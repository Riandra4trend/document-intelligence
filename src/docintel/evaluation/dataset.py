"""The evaluation set: hand-written questions with expected behaviour, key facts and evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from docintel.errors import InvalidRequestError
from docintel.models import AnswerStatus

Category = Literal[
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
]


class EvalCase(BaseModel):
    id: str
    category: Category
    question: str
    # The same question in an analyst's own words, avoiding the report's vocabulary. Used to measure
    # retrieval robustness, since live users will not phrase questions the way the report does.
    paraphrase: str | None = None
    expected_answer: str
    # Behaviour that counts as correct: e.g. [answered], or [partial, not_found] for a question the
    # report can only partly answer.
    accept_status: list[AnswerStatus] = Field(default_factory=lambda: [AnswerStatus.ANSWERED])
    # Facts the answer must state. "a | b" lists alternatives; "1.70..1.72" is an inclusive range.
    key_facts: list[str] = Field(default_factory=list)
    # Specifics that make an answer wrong (an invented value, a back-calculation).
    must_not_include: list[str] = Field(default_factory=list)
    # Evidence as token groups: a chunk containing every token of a group carries that evidence.
    # Measured at chunk level, so the right page with the wrong passage earns no credit.
    evidence: list[list[str]] = Field(default_factory=list)
    evidence_pages: list[int] = Field(default_factory=list)
    acceptable_pages: list[int] = Field(default_factory=list)  # fine to cite, not evidence
    conflict_required: bool = False  # the answer must report a conflict between sources
    fail_if: str = ""  # semantic failure the deterministic check cannot see; given to the judge
    notes: str = ""

    @property
    def needs_evidence(self) -> bool:
        """Cases whose answer rests on specific evidence (as opposed to a plain refusal)."""
        return bool(self.key_facts and self.evidence)

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if AnswerStatus.ANSWERED in self.accept_status and not self.needs_evidence:
            raise ValueError(f"{self.id}: answerable cases need key_facts and evidence")
        return self


def load_cases(path: Path) -> list[EvalCase]:
    try:
        cases = [
            EvalCase.model_validate(item)
            for item in yaml.safe_load(path.read_text(encoding="utf-8"))
        ]
    except (ValidationError, yaml.YAMLError, TypeError) as exc:
        raise InvalidRequestError(f"Invalid evaluation set {path}: {exc}") from exc
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise InvalidRequestError(f"Duplicate case ids in {path}.")
    return cases
