"""Do the answer's citations point at documents the agent actually retrieved?"""

from __future__ import annotations

from ..trace import Case
from . import NOT_APPLICABLE, Metric, Score, register


@register
class CitationValidity(Metric):
    name = "citation_validity"
    description = "Cited ids must exist in the retrieved set; retrieval with no citation scores 0"

    def score(self, case: Case) -> Score:
        docs = case.documents
        if not docs or case.final is None:
            return NOT_APPLICABLE
        cited = case.final.citations
        if not cited:
            return Score(0.0, ["answer uses retrieved documents but cites none"])
        invalid = [c for c in cited if c not in docs]
        reasons = [f"cites {c}, which was never retrieved" for c in invalid]
        return Score(round((len(cited) - len(invalid)) / len(cited), 4), reasons)
