"""Compare a run against a baseline and decide whether CI should fail."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricDelta:
    name: str
    baseline: float | None
    current: float | None
    tolerance: float

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.current is None:
            return None
        return round(self.current - self.baseline, 4)

    @property
    def status(self) -> str:
        if self.baseline is None:
            return "new"
        if self.current is None:
            return "missing"
        if self.delta < -self.tolerance:
            return "regressed"
        if self.delta > self.tolerance:
            return "improved"
        return "ok"


@dataclass(frozen=True)
class CaseDrop:
    case_id: str
    metric: str
    baseline: float
    current: float
    reasons: list[str]


def compare(
    baseline: dict[str, Any],
    current: dict[str, Any],
    tolerance: float = 0.02,
    per_metric: dict[str, float] | None = None,
    case_drop: float = 0.25,
) -> tuple[list[MetricDelta], list[CaseDrop]]:
    per_metric = per_metric or {}
    names = list(dict.fromkeys([*baseline["summary"], *current["summary"]]))
    deltas = [
        MetricDelta(
            name=n,
            baseline=(baseline["summary"].get(n) or {}).get("mean"),
            current=(current["summary"].get(n) or {}).get("mean"),
            tolerance=per_metric.get(n, tolerance),
        )
        for n in names
    ]
    # Case-level drops explain *why* a mean moved, which is what a reviewer needs from a red build.
    before = {c["id"]: c["scores"] for c in baseline.get("cases", [])}
    drops = []
    for case in current.get("cases", []):
        for metric, score in case["scores"].items():
            old = before.get(case["id"], {}).get(metric)
            if old and old["value"] - score["value"] >= case_drop:
                drops.append(CaseDrop(case["id"], metric, old["value"], score["value"], score["reasons"]))
    drops.sort(key=lambda d: d.current - d.baseline)
    return deltas, drops


def failed(deltas: list[MetricDelta]) -> bool:
    return any(d.status in {"regressed", "missing"} for d in deltas)
