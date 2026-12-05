"""Did the calls happen in a sensible order? Longest common subsequence of tool names.

Tool-call accuracy can be perfect while the order is wrong (creating a ticket before checking for an
existing one). This metric scores the order. Arguments are tool_call_accuracy's job.
"""

from __future__ import annotations

from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register


def lcs_length(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


@register
class Trajectory(Metric):
    name = "trajectory"
    description = "Order-aware match of the tool sequence (LCS over the longer sequence)"

    def score(self, case: Case) -> Score:
        expected = [c.tool for c in case.expected.calls]
        actual = [c.tool for c in case.tool_calls]
        if not expected and not actual:
            return NOT_APPLICABLE
        if not case.expected.ordered:
            # Order doesn't matter: compare as multisets.
            common = sum(min(expected.count(t), actual.count(t)) for t in set(expected))
        else:
            common = lcs_length(expected, actual)
        value = common / max(len(expected), len(actual))
        reasons = []
        if value < 1:
            reasons.append(f"expected {' -> '.join(expected) or '(none)'}, got {' -> '.join(actual) or '(none)'}")
        return Score(round(value, 4), reasons)
