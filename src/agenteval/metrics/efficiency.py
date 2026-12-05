"""Did the agent get there without wasted calls? Penalizes repeats and calls beyond the plan."""

from __future__ import annotations

import json

from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register


@register
class Efficiency(Metric):
    name = "efficiency"
    description = "Expected call count over actual, with identical repeated calls counted as waste"

    def score(self, case: Case) -> Score:
        expected = len(case.expected.calls)
        calls = case.tool_calls
        if expected == 0:
            return NOT_APPLICABLE
        succeeded: set[str] = set()
        repeats = 0
        for call in calls:
            key = call.tool + json.dumps(call.args, sort_keys=True)
            # Retrying after an error is reasonable; repeating a call that already succeeded is a loop.
            if key in succeeded:
                repeats += 1
            if call.error is None:
                succeeded.add(key)
        reasons = []
        if repeats:
            reasons.append(f"{repeats} identical repeated call(s)")
        if len(calls) > expected:
            reasons.append(f"{len(calls)} calls for a {expected}-call task")
        value = min(1.0, expected / len(calls)) if calls else 0.0
        if not calls:
            reasons.append("no tool calls")
        return Score(round(value, 4), reasons)
