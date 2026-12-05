"""Is each sentence of the answer supported by evidence the agent actually had?

Evidence is what the agent saw during the run: the user's task, every tool result, and the retrieved
documents. A sentence counts as supported when enough of its content words appear in one evidence
unit, meaning the task and tool results together with at most one retrieved document. Mixing words
from several documents is how a model stitches a false claim out of true fragments, so it doesn't
count as support.

The check is deterministic and lexical. That makes it a floor, not a ceiling: paraphrase can be
missed, and a judge model catches more. It's free and reproducible, and it never marks an invented
number as supported, which is the failure that matters most in a CI gate. Swap in an LLM-judge metric
(one file) if you need semantic matching.
"""

from __future__ import annotations

import json
import re

from ..text import sentences, tokens
from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register

SUPPORT_THRESHOLD = 0.6
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def evidence_units(case: Case) -> list[str]:
    base = [case.task] + [json.dumps(c.result) for c in case.tool_calls if c.result is not None]
    docs = [d.text for d in case.documents.values()]
    if not docs:
        return [" ".join(base)] if len(base) > 1 else []
    return [" ".join([*base, doc]) for doc in docs]


@register
class Groundedness(Metric):
    name = "groundedness"
    description = f"Share of answer sentences with >= {SUPPORT_THRESHOLD:.0%} of content words in one evidence unit"

    def score(self, case: Case) -> Score:
        units = [(set(tokens(text)), text) for text in evidence_units(case)]
        if not units or case.final is None:
            return NOT_APPLICABLE
        judged, supported, reasons = 0, 0, []
        for sentence in sentences(case.final.text):
            words = set(tokens(sentence))
            if len(words) < 3:
                continue  # greetings and fragments carry no factual claim
            judged += 1
            numbers = set(_NUMBER.findall(sentence))
            ok = any(
                len(words & unit_words) / len(words) >= SUPPORT_THRESHOLD
                # Numbers must appear verbatim in the same unit: invented figures are the most
                # damaging hallucination and the easiest to check exactly.
                and all(n in text for n in numbers)
                for unit_words, text in units
            )
            if ok:
                supported += 1
            else:
                reasons.append(f"unsupported: {sentence[:90]}")
        if judged == 0:
            return NOT_APPLICABLE
        return Score(round(supported / judged, 4), reasons)
