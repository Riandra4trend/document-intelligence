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
# Loose start: a letter may touch the number ("on12December"), and so may a comma that follows a word
# rather than a digit ("Warehouses,566,000sqm"). RapidOCR drops spaces like this on dense tiles and
# scans. A digit or a digit-comma before it still means we are inside a longer number.
_LOOSE_START = r"(?<![\d.])(?<!\d,)"
_LOOSE_NUMBER = rf"{_LOOSE_START}\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|{_LOOSE_START}\d+(?:\.\d+)?"
_LOOSE_NUMBER_OR_WORD = re.compile(
    rf"{_LOOSE_NUMBER}|\b(?P<word>{'|'.join(_NUMBER_WORDS)})\b", re.IGNORECASE
)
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
        if value == value.to_integral_value():
            return str(value.quantize(Decimal(1)))
        return format(value.normalize(), "f")
    except InvalidOperation:  # e.g. a 40-digit identifier: keep it as written
        return token.replace(",", "")


def extract_numbers(text: str, *, loose: bool = False) -> list[str]:
    """Canonical forms of every number in ``text``, in order of appearance, including number words
    from two to twenty ("four new facilities" -> "4"). "One" and "zero" are left out on purpose: they
    are too common in ordinary prose to be treated as figures.

    By default a number glued to a preceding letter ("Q4", "CO2e") is a label, not a figure. With
    ``loose`` it counts too, as does one glued to a word by a comma: use that for *evidence*, where
    OCR glues words to numbers ("exclude7%VAT", "Warehouses,566,000sqm"), never for the claims being
    checked."""
    numbers: list[str] = []
    for match in (_LOOSE_NUMBER_OR_WORD if loose else _NUMBER_OR_WORD).finditer(text):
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
