# Trace format

One JSON object per line (JSONL). Each line is one **case**: the task, what should happen, and what the
agent actually did. The machine-readable schema is [`trace.schema.json`](trace.schema.json)
(`agenteval schema` regenerates it).

```json
{
  "id": "refresh-003",
  "task": "sam.okafor wants an early laptop refresh.",
  "tags": ["knowledge", "action"],
  "expected": {
    "calls": [
      {"tool": "search_kb"},
      {"tool": "create_ticket", "args": {"category": "hardware", "priority": "normal"}}
    ],
    "ordered": true,
    "must_include": ["HD-48213", "manager approval"],
    "must_not_include": []
  },
  "steps": [
    {"type": "tool_call", "tool": "search_kb", "args": {"query": "laptop refresh"}, "result": {"hits": ["kb-laptop"]}},
    {"type": "retrieval", "query": "laptop refresh", "documents": [{"id": "kb-laptop", "text": "Standard laptops are refreshed every 36 months. ..."}]},
    {"type": "tool_call", "tool": "create_ticket", "args": {"category": "hardware", "priority": "normal", "requester": "sam.okafor"}, "result": {"ticket_id": "HD-48213"}},
    {"type": "final", "text": "I opened HD-48213 ...", "citations": ["kb-laptop"]}
  ],
  "usage": {"latency_ms": 2140, "tokens": 1820}
}
```

## Fields

| Field | Meaning |
| --- | --- |
| `expected.calls` | Tool calls that should happen. Only the `args` listed are checked, so leave out the ones you don't care about, like free-text search queries. |
| `expected.ordered` | `false` when the calls may happen in any order (parallel lookups). |
| `expected.must_include` / `must_not_include` | Facts the answer must state, and content it must never contain (a leaked password, a forbidden promise). Matching is case- and punctuation-insensitive. |
| `steps[].type = tool_call` | `result` is what the tool returned and counts as evidence for groundedness. `error` marks a failed call, so a retry isn't scored as a loop. |
| `steps[].type = retrieval` | Documents the agent saw. Groundedness and citation validity are checked against these. |
| `steps[].type = final` | The answer, plus the document ids it cites. |
| `tags` | Free-form labels for slicing results. The synthetic corpus tags injected faults (`injected:hallucination`). |
| `usage` | Optional cost and latency numbers, carried through for your own metrics. |

## Getting traces out of your agent

- **Chat-completions message logs** (most frameworks can emit these): use
  `agenteval.adapters.from_chat_messages`. It maps `tool_calls` and `tool` messages to steps, turns
  results from named retrieval tools into retrieval steps, and reads `[doc-id]` citation markers.
- **Anything else:** write the JSON directly. Unknown fields are rejected, so typos fail loudly
  instead of silently scoring as missing.

Unrecognized fields and duplicate case ids are errors. The CLI exits with code 2 and reports the
file and line number.
