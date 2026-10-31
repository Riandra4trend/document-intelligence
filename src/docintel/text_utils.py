"""Small text helpers shared by ingestion, retrieval, verification and evaluation."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

# A number not glued to a preceding letter (so "Q4", "S2" and "CO2e" do not count), with optional
# thousands separators and decimals: "8,420", "1,150.00", "94.0", "2025", "0.42".
_NUMBER = r"(?<![A-Za-z\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z\d.,])\d+(?:\.\d+)?"
_NUMBER_WORDS = {
    word: value
    for value, word in enumerate(
        (
            "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
            "nineteen", "twenty",
        ),
        start=2,
    )
}  # fmt: skip
_NUMBER_OR_WORD = re.compile(rf"{_NUMBER}|\b(?P<word>{'|'.join(_NUMBER_WORDS)})\b", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_MATCHING_TRANSLATION = {
    ord("|"): " ",  # table cell separators
    0x2013: "-",  # en dash
    0x2014: "-",  # em dash
    0x2018: "'",  # curly single quotes
    0x2019: "'",
    0x201C: '"',  # curly double quotes
    0x201D: '"',
}


def normalize_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def canonical_number(token: str) -> str:
    """Render a numeric token canonically so "8,420", "8420" and "8420.00" compare equal."""
    try:
        value = Decimal(token.replace(",", ""))
    except InvalidOperation:
        return token
    if value == value.to_integral_value():
        return str(value.quantize(Decimal(1)))
    return format(value.normalize(), "f")


def extract_numbers(text: str) -> list[str]:
    """Canonical forms of every number in ``text``, in order of appearance, including number words
    from two to twenty ("four new facilities" -> "4"). "One" and "zero" are left out on purpose: they
    are too common in ordinary prose to be treated as figures."""
    numbers: list[str] = []
    for match in _NUMBER_OR_WORD.finditer(text):
        word = match.group("word")
        numbers.append(
            str(_NUMBER_WORDS[word.lower()]) if word else canonical_number(match.group())
        )
    return numbers


def fold_for_matching(text: str) -> str:
    """Lower-case, strip accents, unify dashes/quotes and drop table pipes for fuzzy quote matching."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.translate(_MATCHING_TRANSLATION)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 8,420 -> 8420
    return normalize_whitespace(text.lower())


def approx_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token for English prose) used only for chunk sizing."""
    return max(1, len(text) // 4)
