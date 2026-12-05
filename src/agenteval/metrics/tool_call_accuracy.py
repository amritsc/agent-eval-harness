"""Did the agent call the right tools with the right arguments? F1 over expected calls."""

from __future__ import annotations

from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register
from ._matching import match_calls


@register
class ToolCallAccuracy(Metric):
    name = "tool_call_accuracy"
    description = "F1 of expected tool calls matched by tool name and the listed arguments"

    def score(self, case: Case) -> Score:
        expected, actual = case.expected.calls, case.tool_calls
        if not expected and not actual:
            return NOT_APPLICABLE
        if not expected:
            return Score(0.0, [f"expected no tool calls, got {len(actual)}"])
        pairs, reasons = match_calls(expected, actual)
        precision = len(pairs) / len(actual) if actual else 0.0
        recall = len(pairs) / len(expected)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return Score(round(f1, 4), reasons)
