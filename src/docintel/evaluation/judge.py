"""LLM-as-judge: a semantic second opinion on correctness, reported next to (never instead of) the
deterministic key-fact check. Each case gives the judge an explicit failure condition (``fail_if``)
for what string matching cannot see, such as presenting a corrected figure as the right one."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from docintel.config import Effort
from docintel.evaluation.dataset import EvalCase
from docintel.llm import LLMClient, text_block
from docintel.models import Answer, TokenUsage

JUDGE_SYSTEM_PROMPT = """\
You grade answers produced by a question-answering assistant for company reports. You compare the \
assistant's answer with a reference answer written by a person who read the document. You do not \
see the document; the reference is the ground truth.

Verdicts:
- correct: the assistant's status is one of the acceptable statuses, every key fact of the \
reference is stated correctly (numbers, units, periods, names), and nothing stated contradicts the \
reference. Extra correct context is fine. When the reference says the document cannot answer, a \
correct response says so and does not invent a value; mentioning related information is fine.
- partially_correct: acceptable status and the main fact is right, but a required detail is missing \
or a secondary detail is wrong.
- incorrect: the main fact is wrong or missing, the status is not acceptable, the assistant refuses \
a question the reference answers, it supplies a value the reference says is not in the document, or \
the stated failure condition holds.

Judge substance, not style or length."""


class JudgeVerdict(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"]
    rationale: str


class Judge:
    def __init__(self, llm: LLMClient, *, model: str, effort: Effort) -> None:
        self._llm = llm
        self._model = model
        self._effort = effort

    def grade(self, case: EvalCase, answer: Answer) -> tuple[JudgeVerdict, TokenUsage]:
        acceptable = ", ".join(status.value for status in case.accept_status)
        request = (
            f"<question>{case.question}</question>\n"
            f"<reference_answer>{case.expected_answer}</reference_answer>\n"
            f"<acceptable_statuses>{acceptable}</acceptable_statuses>\n"
            f"<failure_condition>{case.fail_if or 'none beyond the rubric'}</failure_condition>\n"
            f"<assistant_status>{answer.status.value}</assistant_status>\n"
            f"<assistant_answer>{answer.text}</assistant_answer>"
        )
        result = self._llm.structured(
            system=JUDGE_SYSTEM_PROMPT,
            content=[text_block(request)],
            output_type=JudgeVerdict,
            model=self._model,
            effort=self._effort,
            max_tokens=8_000,
        )
        return result.output, result.usage
