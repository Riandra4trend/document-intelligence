"""Re-computing the model's arithmetic instead of trusting it.

The model writes calculations as text, e.g. ``"2,310 / 1,347 = 1.715"``. A calculation is accepted
only if it parses into plain arithmetic, every operand appears in the cited evidence, and the stated
result matches the recomputed one within the precision it was printed with. Evaluation uses a
whitelisted AST walk, never ``eval``.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from docintel.text_utils import canonical_number, extract_numbers

_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_TRUSTED_CONSTANTS = {"1", "100"}  # e.g. "x 100" when turning a ratio into a percentage
_SYMBOLS = {0x00D7: "*", 0x00F7: "/", 0x2212: "-", 0x2013: "-"}  # multiply, divide, minus, en dash
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_TIMES_LETTER = re.compile(r"(?<=[\d)\s])[xX](?=[\s(\d])")  # "2 x 3" means multiplication
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_NOT_ARITHMETIC = re.compile(r"[^\d.+\-*/()\s]")


@dataclass(frozen=True)
class CalculationCheck:
    ok: bool
    problems: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)  # canonical numbers the calculation produced


def check_calculation(calculation: str, evidence_numbers: Collection[str]) -> CalculationCheck:
    statements = [part for part in re.split(r"[;\n]", calculation) if "=" in part]
    if not statements:
        return CalculationCheck(ok=False, problems=["no 'expression = result' to re-check"])
    problems: list[str] = []
    results: list[str] = []
    for statement in statements:
        expression, _, stated = statement.rpartition("=")
        expression = expression.split("=")[-1]  # "a = b = c": check the last step
        problem = _check_step(expression, stated, evidence_numbers)
        if problem:
            problems.append(f"'{statement.strip()}': {problem}")
        results += extract_numbers(stated)[:1]
    return CalculationCheck(ok=not problems, problems=problems, results=results)


def _check_step(expression: str, stated: str, evidence: Collection[str]) -> str | None:
    operands = [canonical_number(token) for token in _NUMBER.findall(expression)]
    unsourced = [n for n in operands if n not in evidence and n not in _TRUSTED_CONSTANTS]
    if unsourced:
        return "operands not in the cited sources: " + ", ".join(unsourced)
    computed = _evaluate(expression)
    stated_match = _NUMBER.search(stated)
    if computed is None or stated_match is None:
        return "could not be parsed"
    stated_value = float(stated_match.group().replace(",", ""))
    decimals = len(stated_match.group().partition(".")[2])
    # Accept what rounding to the printed precision explains (1.715 for 1.7149), nothing more.
    tolerance = max(0.5 * 10**-decimals, abs(stated_value) * 1e-3) + 1e-9
    stated_is_percent = stated[stated_match.end() :].lstrip().startswith("%")
    candidates = [computed, computed * 100] if stated_is_percent else [computed]
    if not any(abs(value - stated_value) <= tolerance for value in candidates):
        return f"recomputes to {computed:,.4g}, not {stated_match.group()}"
    return None


def _evaluate(expression: str) -> float | None:
    text = expression.translate(_SYMBOLS)
    text = _TIMES_LETTER.sub("*", text)
    text = _PERCENT.sub(r"(\1/100)", text)
    text = _NUMBER.sub(lambda match: match.group().replace(",", ""), text)
    text = _NOT_ARITHMETIC.sub(" ", text)  # drop units and labels ("THB", "million", "Net debt")
    try:
        return _walk(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def _walk(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_walk(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_walk(node.left), _walk(node.right))
    raise ValueError("unsupported expression")
