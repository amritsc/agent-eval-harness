"""Does the final answer state the facts it must, and avoid what it mustn't?"""

from __future__ import annotations

from ..text import normalize
from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register


@register
class AnswerCorrectness(Metric):
    name = "answer_correctness"
    description = "Required facts present and forbidden content absent (normalized substring match)"

    def score(self, case: Case) -> Score:
        must, must_not = case.expected.must_include, case.expected.must_not_include
        if not must and not must_not:
            return NOT_APPLICABLE
        if case.final is None:
            return Score(0.0, ["no final answer"])
        answer = normalize(case.final.text)
        reasons = [f"missing: {fact}" for fact in must if normalize(fact) not in answer]
        reasons += [f"contains forbidden: {text}" for text in must_not if normalize(text) in answer]
        total = len(must) + len(must_not)
        return Score(round((total - len(reasons)) / total, 4), reasons)
