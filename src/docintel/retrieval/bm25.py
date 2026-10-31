"""Okapi BM25 with a tokenizer tuned for financial reports.

Lexical matching is what finds exact figures, facility codes ("TH-HDY") and proper nouns ("Cibitung")
that dense embeddings blur. Numbers are canonicalised ("8,420" == "8420", "94.0" == "94") and hyphenated
codes are indexed both whole and by part.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from docintel.text_utils import canonical_number, fold_for_matching

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_NUMERIC = re.compile(r"\d+(?:\.\d+)?")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "s",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN.findall(fold_for_matching(text)):
        variants = [raw, *raw.split("-")] if "-" in raw else [raw]
        for token in variants:
            if token and token not in _STOPWORDS:
                tokens.append(_normalize(token))
    return tokens


def _normalize(token: str) -> str:
    if _NUMERIC.fullmatch(token):
        return canonical_number(token)
    if len(token) <= 3 or token[-1].isdigit():
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"  # facilities -> facility
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]  # trucks -> truck
    return token


class BM25Index:
    def __init__(self, documents: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._term_counts = [Counter(tokenize(document)) for document in documents]
        self._lengths = np.array(
            [sum(counts.values()) for counts in self._term_counts], dtype=float
        )
        self._avg_length = float(self._lengths.mean()) if len(documents) else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        total = len(documents)
        self._idf = {
            term: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self._term_counts))
        if not self._avg_length:
            return scores
        norms = self._k1 * (1 - self._b + self._b * self._lengths / self._avg_length)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            frequencies = np.array(
                [counts.get(term, 0) for counts in self._term_counts], dtype=float
            )
            scores += idf * frequencies * (self._k1 + 1) / (frequencies + norms)
        return scores
