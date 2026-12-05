"""Argument matching shared by the tool-call metrics."""

from __future__ import annotations

from typing import Any

from ..trace import ExpectedCall, ToolCall


def values_match(expected: Any, actual: Any) -> bool:
    """Lenient where models are harmlessly inconsistent: string case and spacing, 2 vs 2.0."""
    if isinstance(expected, str) and isinstance(actual, str):
        return " ".join(expected.lower().split()) == " ".join(actual.lower().split())
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return abs(expected - actual) < 1e-9
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(values_match(e, a) for e, a in zip(expected, actual, strict=True))
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and values_match(v, actual[k]) for k, v in expected.items())
    return expected == actual


def arg_mismatches(expected: ExpectedCall, actual: ToolCall) -> list[str]:
    problems = []
    for key, value in expected.args.items():
        if key not in actual.args:
            problems.append(f"missing arg '{key}'")
        elif not values_match(value, actual.args[key]):
            problems.append(f"'{key}'={actual.args[key]!r}, expected {value!r}")
    return problems


def match_calls(expected: list[ExpectedCall], actual: list[ToolCall]) -> tuple[list[tuple[int, int]], list[str]]:
    """Pair expected calls with actual ones: exact arg matches first, then same-tool fallbacks.

    Returns (pairs of (expected_index, actual_index) that fully match, reasons for every miss).
    """
    unused = set(range(len(actual)))
    pairs: list[tuple[int, int]] = []
    reasons: list[str] = []
    pending: list[int] = []
    for i, exp in enumerate(expected):
        hit = next(
            (j for j in sorted(unused) if actual[j].tool == exp.tool and not arg_mismatches(exp, actual[j])), None
        )
        if hit is None:
            pending.append(i)
        else:
            unused.discard(hit)
            pairs.append((i, hit))
    for i in pending:
        exp = expected[i]
        near = next((j for j in sorted(unused) if actual[j].tool == exp.tool), None)
        if near is None:
            reasons.append(f"never called {exp.tool}")
        else:
            unused.discard(near)
            reasons.append(f"{exp.tool}: " + "; ".join(arg_mismatches(exp, actual[near])))
    reasons.extend(f"unexpected call {actual[j].tool}" for j in sorted(unused))
    return pairs, reasons
