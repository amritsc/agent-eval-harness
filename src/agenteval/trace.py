"""The trace format: what an agent did, and what it should have done.

One JSONL line per case. The format is deliberately framework-neutral, so a LangGraph run, an
Agent Framework run or a hand-rolled loop can all be exported into it. See docs/TRACE-FORMAT.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExpectedCall(_Strict):
    tool: str
    # Only the arguments listed here are checked; anything else the agent passes is ignored.
    args: dict[str, Any] = Field(default_factory=dict)


class Expected(_Strict):
    calls: list[ExpectedCall] = Field(default_factory=list, description="Tool calls in the order they should happen")
    ordered: bool = Field(True, description="False when the calls may happen in any order")
    must_include: list[str] = Field(default_factory=list, description="Facts the final answer must state")
    must_not_include: list[str] = Field(default_factory=list, description="Content the answer must not contain")


class Document(_Strict):
    id: str
    text: str


class ToolCall(_Strict):
    type: Literal["tool_call"] = "tool_call"
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = Field(None, description="What the tool returned; counts as evidence for groundedness")
    error: str | None = None


class Retrieval(_Strict):
    type: Literal["retrieval"] = "retrieval"
    query: str
    documents: list[Document]


class Final(_Strict):
    type: Literal["final"] = "final"
    text: str
    citations: list[str] = Field(default_factory=list, description="Document ids the answer cites")


Step = Annotated[ToolCall | Retrieval | Final, Field(discriminator="type")]


class Case(_Strict):
    id: str
    task: str
    expected: Expected
    steps: list[Step]
    tags: list[str] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict, description="Optional: latency_ms, tokens, cost")

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [s for s in self.steps if isinstance(s, ToolCall)]

    @property
    def documents(self) -> dict[str, Document]:
        return {d.id: d for s in self.steps if isinstance(s, Retrieval) for d in s.documents}

    @property
    def final(self) -> Final | None:
        finals = [s for s in self.steps if isinstance(s, Final)]
        return finals[-1] if finals else None


class TraceError(ValueError):
    pass


def load_cases(path: Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise TraceError(f"{path}:{lineno}: {exc}") from exc
        if case.id in seen:
            raise TraceError(f"{path}:{lineno}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise TraceError(f"{path}: no cases")
    return cases


def json_schema() -> dict[str, Any]:
    return TypeAdapter(Case).json_schema()
