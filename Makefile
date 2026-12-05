.PHONY: test lint data baseline check

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

data:
	uv run python scripts/make_traces.py

baseline: data
	uv run agenteval check --traces data/traces.jsonl --baseline baseline.json --update-baseline

check:
	uv run agenteval check --traces data/traces.jsonl --baseline baseline.json
