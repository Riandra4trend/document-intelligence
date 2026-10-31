"""Re-computing the model's arithmetic instead of trusting it.

The model writes each computed value as one step, e.g. ``"1,250 / 500 = 2.5"``, or a count as
``"count(Site A, Site B, Site C) = 3"``. A step is accepted only if:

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
        expression, _, stated = statement.rpartition("=")
        expression = expression.split("=")[-1]  # "a = b = c": check the last step
        stated = stated.translate(_SYMBOLS)
        count = _COUNT.match(expression)
        if count:
            value, problem = _check_count(count.group("items"), stated, folded_evidence)
        else:
            value, problem = _check_step(expression, stated, known)
        if problem or value is None:
            problems.append(f"'{statement.strip()}': {problem}")
            continue
        result = canonical_number(_stated_number(stated) or "")
        results.append(result)
        values.append(value)
        known.add(result.lstrip("-"))  # later steps may build on an accepted result
    return CalculationCheck(ok=not problems, problems=problems, results=results, values=values)


def _check_count(items_text: str, stated: str, folded_evidence: str) -> tuple[float | None, str]:
    items = [item.strip() for item in items_text.split(",") if item.strip()]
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
    decimals = len(stated_token.partition(".")[2])
    tolerance = 0.5 * 10**-decimals + 1e-9  # what rounding to the printed precision explains
    for value in readings:
        if abs(value - stated_value) <= tolerance:
            return value, ""
    return None, f"recomputes to {readings[0]:,.4g}, not {stated_token}"


def _stated_number(stated: str) -> str | None:
    match = _SIGNED_NUMBER.search(stated)
    return match.group() if match else None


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
