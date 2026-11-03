"""Re-computing the model's arithmetic instead of trusting it.

The model writes each computed value as one step, e.g. ``"1,250 / 500 = 2.5"``, or a count as
``"count(Site A, Site B, Site C) = 3"``. In a chain such as ``"2,310 / 1,347 = 1.715 = 1.71"`` every
link that ends in a printed value is a step of its own. A step is accepted only if:

* every operand appears in the cited evidence (or is the result of an earlier accepted step), and
  every counted item occurs in the cited evidence, without repeats;
* the stated result equals the recomputed one to the precision it is printed with - no relative slack,
  so a sum that is off by 15 fails however large it is.

Percentages are read both ways ("31%" as 0.31 in "8,420 x 31%", as 31 in "38% - 34% = 4 pp"), and a
result printed with % is compared after x100 unless the expression already multiplies by 100.
Evaluation uses a whitelisted AST walk, never ``eval``.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from docintel.text_utils import canonical_number, extract_numbers, fold_for_matching

_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_TRUSTED_CONSTANTS = {"100"}  # turning a ratio into a percentage
_SYMBOLS = {0x00D7: "*", 0x00F7: "/", 0x2212: "-", 0x2013: "-"}  # multiply, divide, minus, en dash
_COUNT = re.compile(r"^\s*count\s*\((?P<items>.*)\)\s*$", re.IGNORECASE | re.DOTALL)
_TIMES_LETTER = re.compile(r"(?<=[\d)\s])[xX](?=[\s(\d])")  # "2 x 3" means multiplication
_LABEL = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\b")  # words and labels such as Q4 or FY2025
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_SIGNED_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_NOT_ARITHMETIC = re.compile(r"[^\d.+\-*/()\s]")


@dataclass(frozen=True)
class CalculationCheck:
    ok: bool
    problems: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)  # canonical stated results of accepted steps
    values: list[float] = field(default_factory=list)  # their exact recomputed values


def check_calculation(
    calculation: str, evidence_numbers: Collection[str], evidence_text: str
) -> CalculationCheck:
    statements = [part for part in re.split(r"[;\n]", calculation) if "=" in part]
    if not statements:
        return CalculationCheck(ok=False, problems=["no 'expression = result' to re-check"])
    known = set(evidence_numbers)
    folded_evidence = fold_for_matching(evidence_text)
    problems: list[str] = []
    results: list[str] = []
    values: list[float] = []
    for statement in statements:
        parts = statement.split("=")
        # Every link that ends in a printed value is re-checked, not just the last one, so a wrong
        # first step cannot hide behind a right second one. A label on the far left is skipped.
        links = [
            (parts[j - 1], parts[j])
            for j in range(1, len(parts))
            if j == len(parts) - 1 or _is_printed_value(parts[j])
        ]
        carried: float | None = None  # exact value of the previous link: 1.7149, not its "1.715"
        for expression, stated_part in links:
            stated = stated_part.translate(_SYMBOLS)
            count = _COUNT.match(expression)
            if count:
                value, problem = _check_count(count.group("items"), stated, folded_evidence)
            elif carried is not None and _is_printed_value(expression):
                value, problem = _check_rounding(carried, stated)
            else:
                value, problem = _check_step(expression, stated, known)
            if problem or value is None:
                problems.append(f"'{statement.strip()}': {problem}")
                break
            result = canonical_number(_stated_number(stated) or "")
            results.append(result)
            values.append(value)
            known.add(result.lstrip("-"))  # later steps may build on an accepted result
            carried = value
    return CalculationCheck(ok=not problems, problems=problems, results=results, values=values)


def _check_count(items_text: str, stated: str, folded_evidence: str) -> tuple[float | None, str]:
    # Items are comma-separated unless a name has its own comma ("Cikarang, Bekasi"); then they are
    # separated with "|" (";" already separates calculation steps).
    separator = "|" if "|" in items_text else ","
    items = [item.strip() for item in items_text.split(separator) if item.strip()]
    folded = [fold_for_matching(item) for item in items]
    if len(set(folded)) != len(folded):
        return None, "lists an item more than once"
    missing = [item for item, key in zip(items, folded, strict=True) if key not in folded_evidence]
    if missing:
        return None, "items not in the cited sources: " + ", ".join(missing)
    if _stated_number(stated) != str(len(items)):
        return None, f"lists {len(items)} items"
    return float(len(items)), ""


def _check_step(expression: str, stated: str, known: Collection[str]) -> tuple[float | None, str]:
    text = _LABEL.sub(" ", _TIMES_LETTER.sub("*", expression.translate(_SYMBOLS)))
    unsourced = [
        number
        for number in extract_numbers(text)
        if number not in known and number not in _TRUSTED_CONSTANTS
    ]
    if unsourced:
        return None, "operands not in the cited sources: " + ", ".join(unsourced)
    stated_token = _stated_number(stated)
    readings = [
        value
        for value in (_evaluate(_PERCENT.sub(r"(\1/100)", text)), _evaluate(text))
        if value is not None
    ]
    if stated_token is None or not readings:
        return None, "could not be parsed"
    stated_value = float(stated_token.replace(",", ""))
    after = stated[stated.index(stated_token) + len(stated_token) :]
    if after.lstrip().startswith("%") and "100" not in extract_numbers(text):
        readings = [value * 100 for value in readings]
    for value in readings:
        if abs(value - stated_value) <= _tolerance(stated_token):
            return value, ""
    return None, f"recomputes to {readings[0]:,.4g}, not {stated_token}"


def _check_rounding(exact: float, stated: str) -> tuple[float | None, str]:
    """A later link of a chain must round from the exact value, so "1.7149 = 1.715 = 1.72" fails."""
    stated_token = _stated_number(stated)
    if stated_token is None:
        return None, "could not be parsed"
    if abs(exact - float(stated_token.replace(",", ""))) <= _tolerance(stated_token):
        return exact, ""
    return None, f"{exact:,.4g} does not round to {stated_token}"


def _tolerance(stated_token: str) -> float:
    """What rounding to the printed precision explains: 0.005 for "1.71", 0.5 for "2,610"."""
    return 0.5 * 10.0 ** -len(stated_token.partition(".")[2]) + 1e-9


def _stated_number(stated: str) -> str | None:
    match = _SIGNED_NUMBER.search(stated)
    return match.group() if match else None


def _is_printed_value(part: str) -> bool:
    """One number and no operators: "1.715", "27.4%", "1.71x", "THB 2,610 million"."""
    text = _TIMES_LETTER.sub("*", part.translate(_SYMBOLS))
    return len(_SIGNED_NUMBER.findall(text)) == 1 and not re.search(r"[+*/()]", text)


def _evaluate(expression: str) -> float | None:
    text = _NUMBER.sub(lambda match: match.group().replace(",", ""), expression)
    text = _NOT_ARITHMETIC.sub(" ", text)  # units and stray symbols
    try:
        return _walk(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def _walk(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_walk(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_walk(node.left), _walk(node.right))
    raise ValueError("unsupported expression")
