import json

from agenteval.adapters import from_chat_messages
from agenteval.metrics import build
from agenteval.trace import Final, Retrieval, ToolCall

MESSAGES = [
    {"role": "system", "content": "You are a helpdesk agent."},
    {"role": "user", "content": "What are the password rules?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_kb", "arguments": '{"query": "password"}'}}
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "content": json.dumps([{"id": "kb-password", "text": "Passwords must be at least 14 characters long."}]),
    },
    {"role": "assistant", "content": "Passwords must be at least 14 characters long [kb-password]."},
]


def test_converts_tool_calls_retrieval_and_citations():
    case = from_chat_messages("c", MESSAGES, {"calls": [{"tool": "search_kb"}], "must_include": ["14 characters"]})
    kinds = [type(s) for s in case.steps]
    assert kinds == [ToolCall, Retrieval, Final]
    assert case.tool_calls[0].args == {"query": "password"}
    assert case.final.citations == ["kb-password"]
    assert case.final.text == "Passwords must be at least 14 characters long."
    scores = {m.name: m.score(case).value for m in build()}
    assert all(v == 1.0 for v in scores.values()), scores


def test_malformed_arguments_are_kept():
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "get_ticket", "arguments": "{oops"}}]},
    ]
    case = from_chat_messages("c", messages, {"calls": [{"tool": "get_ticket", "args": {"ticket_id": "1"}}]})
    assert case.tool_calls[0].args == {"_raw": "{oops"}
    assert build(["tool_call_accuracy"])[0].score(case).value == 0.0
