"""End-to-end: the CLI on the shipped corpus behaves like the CI gate it's meant to be."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from agenteval.__main__ import main
from agenteval.compare import compare, failed

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data/traces.jsonl"
REGRESSED = ROOT / "data/traces-regressed.jsonl"
BASELINE = ROOT / "baseline.json"


def test_baseline_matches_the_corpus(tmp_path):
    out = tmp_path / "r.json"
    assert main(["run", "--traces", str(TRACES), "--out", str(out)]) == 0
    assert out.read_text() == BASELINE.read_text(), "baseline.json is stale; run `make baseline`"


def test_check_passes_on_baseline_corpus(capsys):
    assert main(["check", "--traces", str(TRACES), "--baseline", str(BASELINE)]) == 0
    assert "within tolerance" in capsys.readouterr().out


def test_check_fails_on_regressed_corpus_and_explains(tmp_path, capsys):
    report = tmp_path / "report.md"
    code = main(["check", "--traces", str(REGRESSED), "--baseline", str(BASELINE), "--report", str(report)])
    assert code == 1
    text = report.read_text()
    assert "❌ regressed" in text
    assert "`groundedness`" in text
    assert "Biggest case-level drops" in text


def test_per_metric_tolerance_can_waive_a_regression(capsys):
    loose = [f"--metric-tolerance={m}=0.5" for m in ("groundedness", "tool_call_accuracy", "citation_validity")]
    assert main(["check", "--traces", str(REGRESSED), "--baseline", str(BASELINE), *loose]) == 0


def test_step_summary_is_written(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    main(["check", "--traces", str(TRACES), "--baseline", str(BASELINE)])
    assert "Agent eval" in summary.read_text()


def test_update_baseline(tmp_path):
    target = tmp_path / "b.json"
    assert main(["check", "--traces", str(TRACES), "--baseline", str(target), "--update-baseline"]) == 0
    assert json.loads(target.read_text())["cases_total"] == 60


def test_missing_metric_in_current_run_fails():
    baseline = json.loads(BASELINE.read_text())
    current = json.loads(BASELINE.read_text())
    current["summary"].pop("groundedness")
    deltas, _ = compare(baseline, current)
    assert failed(deltas)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"id": "a"}\n', "traces.jsonl:1"),
        ("not json\n", "traces.jsonl:1"),
        ("", "no cases"),
    ],
)
def test_bad_trace_files_exit_2(tmp_path, capsys, content, message):
    bad = tmp_path / "traces.jsonl"
    bad.write_text(content)
    assert main(["run", "--traces", str(bad)]) == 2
    assert message in capsys.readouterr().err


def test_duplicate_ids_are_rejected(tmp_path, capsys):
    line = TRACES.read_text().splitlines()[0]
    bad = tmp_path / "traces.jsonl"
    bad.write_text(line + "\n" + line + "\n")
    assert main(["run", "--traces", str(bad)]) == 2
    assert "duplicate case id" in capsys.readouterr().err


def test_a_new_metric_is_one_file(tmp_path, monkeypatch):
    """Drop a module into the metrics package and it's picked up with no other edits."""
    import sys

    import agenteval.metrics as pkg

    monkeypatch.setattr(pkg, "_REGISTRY", dict(pkg._REGISTRY))
    monkeypatch.delitem(sys.modules, "agenteval.metrics.answer_length", raising=False)
    pkg_dir = tmp_path / "pkgcopy"
    shutil.copytree(Path(pkg.__file__).parent, pkg_dir / "metrics")
    (pkg_dir / "metrics" / "answer_length.py").write_text(
        "from agenteval.metrics import Metric, Score, register\n"
        "@register\n"
        "class AnswerLength(Metric):\n"
        "    name = 'answer_length'\n"
        "    description = 'shorter is better'\n"
        "    def score(self, case):\n"
        "        return Score(1.0 if case.final and len(case.final.text) < 400 else 0.0)\n"
    )
    monkeypatch.setattr(pkg, "__path__", [str(pkg_dir / "metrics")])
    assert "answer_length" in pkg.available()
