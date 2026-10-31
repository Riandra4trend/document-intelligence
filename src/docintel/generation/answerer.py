"""Grounded answer generation: one structured model call, then deterministic verification."""

from __future__ import annotations

from collections.abc import Sequence

from docintel.config import Effort
from docintel.generation.prompts import (
    ANSWER_SYSTEM_PROMPT,
    CONDENSE_SYSTEM_PROMPT,
    DraftAnswer,
    StandaloneQuestion,
    render_condense_request,
    render_question,
    render_sources,
)
from docintel.generation.verification import verify
from docintel.llm import LLMClient, text_block
from docintel.models import (
    Answer,
    AnswerStatus,
    Conflict,
    ConversationTurn,
    RetrievedChunk,
    TokenUsage,
)

NO_SOURCES_MESSAGE = "The documents contain nothing relevant to this question."


class Answerer:
    def __init__(self, llm: LLMClient, *, model: str, effort: Effort) -> None:
        self._llm = llm
        self._model = model
        self._effort = effort

    def answer(
        self,
        *,
        question: str,
        search_query: str,
        sources: Sequence[RetrievedChunk],
        cache_sources: bool = False,
    ) -> Answer:
        """``cache_sources`` marks the source block for prompt caching: worth it only when the
        same sources are sent with many questions (the full-document baseline)."""
        if not sources:
            return Answer(
                question=question,
                search_query=search_query,
                status=AnswerStatus.NOT_FOUND,
                text=NO_SOURCES_MESSAGE,
                grounded=True,
            )
        result = self._llm.structured(
            system=ANSWER_SYSTEM_PROMPT,
            content=[
                text_block(render_sources(sources), cache=cache_sources),
                text_block(render_question(search_query)),
            ],
            output_type=DraftAnswer,
            model=self._model,
            effort=self._effort,
        )
        draft = result.output
        checked = verify(draft, sources, search_query)
        return Answer(
            question=question,
            search_query=search_query,
            status=AnswerStatus(draft.status),
            text=draft.answer,
            grounded=checked.grounded,
            citations=checked.citations,
            conflicts=[
                Conflict(summary=c.summary, source_ids=c.source_ids) for c in draft.conflicts
            ],
            calculation=draft.calculation.strip() or None,
            warnings=checked.warnings,
            sources=list(sources),
            usage=result.usage,
            model=result.model,
        )

    def standalone_question(
        self, question: str, history: Sequence[ConversationTurn]
    ) -> tuple[str, TokenUsage]:
        """Rewrite a follow-up ("and in 2024?") into a self-contained retrieval query."""
        if not history:
            return question, TokenUsage()
        result = self._llm.structured(
            system=CONDENSE_SYSTEM_PROMPT,
            content=[text_block(render_condense_request(history, question))],
            output_type=StandaloneQuestion,
            model=self._model,
            effort="low",
            max_tokens=4_000,
        )
        return result.output.question.strip() or question, result.usage
