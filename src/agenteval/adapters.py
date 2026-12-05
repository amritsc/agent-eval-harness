"""Convert agent logs into the trace format.

`from_chat_messages` handles the chat-completions message shape that most frameworks can emit:
assistant messages carrying `tool_calls`, and `tool` messages carrying results. Retrieval tools are
recognized by name, and their results become Retrieval steps so groundedness can see the documents.
Citations are read from `[doc-id]` markers in the final answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from .trace import Case

_CITATION = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


def _parse(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def from_chat_messages(
    case_id: str,
    messages: list[dict[str, Any]],
    expected: dict[str, Any],
    retrieval_tools: Iterable[str] = ("search", "retrieve", "search_kb"),
) -> Case:
    retrieval_tools = set(retrieval_tools)
    task = next((m["content"] for m in messages if m.get("role") == "user"), "")
    pending: dict[str, dict[str, Any]] = {}  # tool_call_id -> step awaiting its result
    steps: list[dict[str, Any]] = []
    final_text = None

    for message in messages:
        role = message.get("role")
        if role == "assistant":
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function", {})
                step = {"type": "tool_call", "tool": fn.get("name", ""), "args": _parse(fn.get("arguments") or {})}
                if not isinstance(step["args"], dict):
                    step["args"] = {"_raw": step["args"]}  # malformed arguments are still scored, not dropped
                steps.append(step)
                pending[tc.get("id", "")] = step
            if message.get("content") and not message.get("tool_calls"):
                final_text = message["content"]
        elif role == "tool":
            step = pending.pop(message.get("tool_call_id", ""), None)
            if step is None:
                continue
            result = _parse(message.get("content"))
            step["result"] = result
            if step["tool"] in retrieval_tools and isinstance(result, list):
                documents = [{"id": str(d["id"]), "text": str(d["text"])} for d in result if "id" in d and "text" in d]
                query = str(step["args"].get("query", ""))
                steps.append({"type": "retrieval", "query": query, "documents": documents})

    if final_text is not None:
        citations = list(dict.fromkeys(_CITATION.findall(final_text)))
        clean = _CITATION.sub("", final_text).replace(" .", ".").strip()
        steps.append({"type": "final", "text": clean, "citations": citations})
    return Case.model_validate({"id": case_id, "task": task, "expected": expected, "steps": steps})
