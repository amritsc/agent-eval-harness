"""agenteval command line.

agenteval run     --traces data/traces.jsonl --out results.json
agenteval check   --traces data/traces.jsonl --baseline baseline.json   # exit 1 on regression
agenteval metrics                                                      # list registered metrics
agenteval schema                                                       # JSON Schema of a trace line
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import metrics as metric_registry
from .compare import compare, failed
from .report import comparison, summary_table
from .runner import evaluate
from .trace import TraceError, json_schema, load_cases


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _tolerances(values: list[str]) -> dict[str, float]:
    out = {}
    for item in values:
        name, _, value = item.partition("=")
        out[name] = float(value)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agenteval", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--traces", type=Path, required=True)
        p.add_argument("--metrics", help="comma-separated subset (default: all)")
        p.add_argument("--out", type=Path, help="write full results JSON here")
        if name == "check":
            p.add_argument("--baseline", type=Path, required=True)
            p.add_argument("--tolerance", type=float, default=0.02, help="allowed drop in a metric mean")
            p.add_argument("--metric-tolerance", action="append", default=[], metavar="NAME=VALUE")
            p.add_argument("--update-baseline", action="store_true", help="accept this run as the new baseline")
            p.add_argument("--report", type=Path, help="write the markdown report here")
    sub.add_parser("metrics")
    sub.add_parser("schema")
    args = parser.parse_args(argv)

    if args.command == "metrics":
        for name, cls in metric_registry.available().items():
            print(f"{name:20} {cls.description}")
        return 0
    if args.command == "schema":
        print(json.dumps(json_schema(), indent=2))
        return 0

    try:
        cases = load_cases(args.traces)
        selected = metric_registry.build(args.metrics.split(",") if args.metrics else None)
    except (TraceError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = evaluate(cases, selected)
    if args.out:
        _write_json(args.out, result)

    if args.command == "run":
        print(summary_table(result))
        return 0

    if args.update_baseline:
        _write_json(args.baseline, result)
        print(f"baseline updated: {args.baseline}")
        return 0
    if not args.baseline.is_file():
        print(f"error: baseline {args.baseline} not found (create it with --update-baseline)", file=sys.stderr)
        return 2
    baseline = json.loads(args.baseline.read_text())
    deltas, drops = compare(baseline, result, args.tolerance, _tolerances(args.metric_tolerance))
    report = comparison(deltas, drops)
    print(report)
    if args.report:
        args.report.write_text(report)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
    return 1 if failed(deltas) else 0


if __name__ == "__main__":
    sys.exit(main())
