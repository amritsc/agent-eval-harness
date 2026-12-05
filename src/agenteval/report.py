"""Markdown reports, sized for a pull request comment or a GitHub job summary."""

from __future__ import annotations

from typing import Any

from .compare import CaseDrop, MetricDelta

ICONS = {"ok": "✅", "improved": "⬆️", "regressed": "❌", "new": "🆕", "missing": "⚠️"}


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def summary_table(result: dict[str, Any]) -> str:
    lines = ["| Metric | Mean | Cases |", "| --- | ---: | ---: |"]
    for name, s in result["summary"].items():
        lines.append(f"| `{name}` | {_fmt(s['mean'])} | {s['n']} |")
    return "\n".join(lines)


def comparison(deltas: list[MetricDelta], drops: list[CaseDrop], max_cases: int = 10) -> str:
    regressed = [d for d in deltas if d.status in {"regressed", "missing"}]
    head = "### ❌ Agent eval regressed" if regressed else "### ✅ Agent eval within tolerance"
    lines = [head, "", "| Metric | Baseline | Current | Δ | Tolerance | |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    for d in deltas:
        delta = "—" if d.delta is None else f"{d.delta:+.3f}"
        status = f"{ICONS[d.status]} {d.status}"
        lines.append(
            f"| `{d.name}` | {_fmt(d.baseline)} | {_fmt(d.current)} | {delta} | ±{d.tolerance:.3f} | {status} |"
        )
    if drops:
        lines += ["", f"**Biggest case-level drops** (showing {min(len(drops), max_cases)} of {len(drops)})", ""]
        for drop in drops[:max_cases]:
            why = "; ".join(drop.reasons[:2]) or "no reason recorded"
            lines.append(f"- `{drop.case_id}` · `{drop.metric}` {drop.baseline:.2f} → {drop.current:.2f}: {why}")
    return "\n".join(lines) + "\n"
