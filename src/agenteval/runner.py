"""Score every case with every metric and aggregate."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from .metrics import Metric
from .trace import Case


def evaluate(cases: list[Case], metrics: list[Metric]) -> dict[str, Any]:
    per_case = []
    values: dict[str, list[float]] = defaultdict(list)
    for case in cases:
        scores = {}
        for metric in metrics:
            score = metric.score(case)
            if not score.applicable:
                continue
            values[metric.name].append(score.value)
            scores[metric.name] = {"value": score.value, "reasons": score.reasons}
        per_case.append({"id": case.id, "tags": case.tags, "scores": scores})

    summary = {
        m.name: {
            "mean": round(mean(values[m.name]), 4) if values[m.name] else None,
            "n": len(values[m.name]),
            "description": m.description,
        }
        for m in metrics
    }
    # No timestamps or paths: identical inputs give a byte-identical file, so baselines diff cleanly.
    return {"cases_total": len(cases), "summary": summary, "cases": per_case}
