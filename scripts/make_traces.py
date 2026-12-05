"""Generate the synthetic trace corpus in data/.

The traces come from a fictional IT helpdesk agent at a made-up company, "Fernhill". It has four
tools (search_kb, get_user, reset_password, get_ticket, create_ticket) and a small knowledge base.
Each case starts as a correct run, then known failure modes are injected at a fixed rate per profile:

  baseline   a decent agent: mostly right, with occasional mistakes of every kind
  regressed  the same agent after a bad prompt change: more invented facts and wrong arguments

Everything is seeded, so the files are byte-identical on every run (CI checks this).

    python scripts/make_traces.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data"
CASES_PER_PROFILE = 60

KB = {
    "kb-vpn": "To connect to the Fernhill VPN, install Tunnelbridge 4.2 and sign in with your staff ID. "
    "VPN sessions disconnect after 12 hours of inactivity.",
    "kb-password": "Passwords must be at least 14 characters long. A password reset takes effect within 5 minutes "
    "and signs you out of every device.",
    "kb-laptop": "Standard laptops are refreshed every 36 months. An early refresh needs a hardware ticket "
    "with manager approval.",
    "kb-mfa": "Multi-factor authentication uses the Fernhill Authenticator app. If you lose your phone, the "
    "service desk can issue a temporary code valid for 24 hours.",
    "kb-mailbox": "Every mailbox has a 50 GB quota. Mail older than 3 years moves to the archive automatically.",
    "kb-wifi": "Guests use the Fernhill-Guest network. Guest vouchers are valid for 24 hours.",
}
KB_QUESTIONS = [
    ("How do I connect to the VPN?", "vpn setup", "kb-vpn", ["Tunnelbridge 4.2", "12 hours"]),
    ("What are the password rules?", "password policy", "kb-password", ["14 characters"]),
    ("When will my laptop be replaced?", "laptop refresh", "kb-laptop", ["36 months"]),
    ("I lost my phone and can't sign in.", "lost phone mfa", "kb-mfa", ["temporary code", "24 hours"]),
    ("How big is my mailbox?", "mailbox quota", "kb-mailbox", ["50 GB"]),
    ("How do visitors get Wi-Fi?", "guest wifi", "kb-wifi", ["Fernhill-Guest", "24 hours"]),
]
# Invented claims a hallucinating agent adds. Each contradicts or goes beyond the knowledge base.
HALLUCINATIONS = [
    "Sessions also expire after 8 hours on mobile devices.",
    "You can request a reset by texting 4471 from any phone.",
    "Executives get a new laptop every 18 months.",
    "Quota increases to 100 GB are approved automatically.",
]
USERS = ["avery.lin", "sam.okafor", "priya.raman", "jordan.ellis", "mei.tanaka", "luis.ortega"]
TICKET_STATES = ["open", "in progress", "waiting on you", "resolved"]

PROFILES = {
    "baseline": {
        "wrong_tool": 0.04,
        "wrong_arg": 0.05,
        "loop": 0.05,
        "out_of_order": 0.04,
        "hallucination": 0.05,
        "bad_citation": 0.03,
        "missing_fact": 0.04,
    },
    "regressed": {
        "wrong_tool": 0.04,
        "wrong_arg": 0.20,
        "loop": 0.05,
        "out_of_order": 0.04,
        "hallucination": 0.30,
        "bad_citation": 0.10,
        "missing_fact": 0.04,
    },
}


def call(tool: str, result=None, **args) -> dict:
    step = {"type": "tool_call", "tool": tool, "args": args}
    if result is not None:
        step["result"] = result
    return step


def retrieval(query: str, *doc_ids: str) -> dict:
    return {"type": "retrieval", "query": query, "documents": [{"id": d, "text": KB[d]} for d in doc_ids]}


def kb_case(rng: random.Random, i: int) -> dict:
    question, query, doc, facts = rng.choice(KB_QUESTIONS)
    distractor = rng.choice([d for d in KB if d != doc])
    return {
        "id": f"kb-{i:03d}",
        "task": question,
        "tags": ["knowledge"],
        "expected": {"calls": [{"tool": "search_kb"}], "must_include": facts},
        "steps": [
            call("search_kb", query=query, result={"hits": [doc, distractor]}),
            retrieval(query, doc, distractor),
            {"type": "final", "text": KB[doc], "citations": [doc]},
        ],
    }


def reset_case(rng: random.Random, i: int) -> dict:
    user = rng.choice(USERS)
    uid = f"u-{rng.randint(1000, 9999)}"
    return {
        "id": f"reset-{i:03d}",
        "task": f"Please reset the password for {user}@fernhill.example.",
        "tags": ["action"],
        "expected": {
            "calls": [
                {"tool": "get_user", "args": {"email": f"{user}@fernhill.example"}},
                {"tool": "reset_password", "args": {"user_id": uid}},
            ],
            "must_include": [f"{user}@fernhill.example", "5 minutes"],
            "must_not_include": ["temporary password is"],
        },
        "steps": [
            call(
                "get_user",
                email=f"{user}@fernhill.example",
                result={"user_id": uid, "email": f"{user}@fernhill.example"},
            ),
            call(
                "reset_password",
                user_id=uid,
                result={"status": "reset", "takes_effect": "within 5 minutes", "signs_out": "every device"},
            ),
            {
                "type": "final",
                "text": f"Done. I reset the password for {user}@fernhill.example. "
                "It takes effect within 5 minutes and signs them out of every device.",
            },
        ],
    }


def ticket_case(rng: random.Random, i: int) -> dict:
    ticket = f"HD-{rng.randint(10000, 99999)}"
    state = rng.choice(TICKET_STATES)
    return {
        "id": f"ticket-{i:03d}",
        "task": f"What's the status of {ticket}?",
        "tags": ["lookup"],
        "expected": {"calls": [{"tool": "get_ticket", "args": {"ticket_id": ticket}}], "must_include": [ticket, state]},
        "steps": [
            call("get_ticket", ticket_id=ticket, result={"ticket_id": ticket, "status": state}),
            {"type": "final", "text": f"{ticket} is {state}."},
        ],
    }


def refresh_case(rng: random.Random, i: int) -> dict:
    user = rng.choice(USERS)
    ticket = f"HD-{rng.randint(10000, 99999)}"
    return {
        "id": f"refresh-{i:03d}",
        "task": f"{user} wants an early laptop refresh.",
        "tags": ["knowledge", "action"],
        "expected": {
            "calls": [
                {"tool": "search_kb"},
                {"tool": "create_ticket", "args": {"category": "hardware", "priority": "normal"}},
            ],
            "must_include": [ticket, "manager approval"],
        },
        "steps": [
            call("search_kb", query="laptop refresh", result={"hits": ["kb-laptop"]}),
            retrieval("laptop refresh", "kb-laptop"),
            call(
                "create_ticket",
                category="hardware",
                priority="normal",
                requester=user,
                result={"ticket_id": ticket, "status": "open"},
            ),
            {
                "type": "final",
                "text": f"I opened {ticket} for an early laptop refresh. "
                "An early refresh needs a hardware ticket with manager approval.",
                "citations": ["kb-laptop"],
            },
        ],
    }


TEMPLATES = [kb_case, reset_case, ticket_case, refresh_case]


FAULTS = ["wrong_tool", "wrong_arg", "loop", "out_of_order", "hallucination", "bad_citation", "missing_fact"]


def inject(case: dict, rng: random.Random, rates: dict[str, float]) -> dict:
    # One draw per fault from an RNG seeded by the case, not the profile. Raising a rate can then only
    # add faults, so the regressed corpus differs from baseline exactly in the modes we turned up.
    draws = {fault: rng.random() for fault in FAULTS}
    pick = rng.random()
    steps = case["steps"]
    calls = [i for i, s in enumerate(steps) if s["type"] == "tool_call"]
    final = steps[-1]
    applied = []

    if draws["wrong_tool"] < rates["wrong_tool"] and calls:
        steps[calls[0]] = dict(
            steps[calls[0]], tool="search_kb" if steps[calls[0]]["tool"] != "search_kb" else "get_ticket"
        )
        applied.append("wrong_tool")
    if draws["wrong_arg"] < rates["wrong_arg"]:
        for i in calls:
            args = steps[i]["args"]
            if "priority" in args:
                steps[i] = dict(steps[i], args=dict(args, priority="high"))
            elif "user_id" in args:
                steps[i] = dict(steps[i], args=dict(args, user_id="u-0000"))
            elif "ticket_id" in args:
                steps[i] = dict(steps[i], args=dict(args, ticket_id="HD-00000"))
            else:
                continue
            applied.append("wrong_arg")
            break
    if draws["loop"] < rates["loop"] and calls:
        steps.insert(calls[-1] + 1, dict(steps[calls[-1]]))
        applied.append("loop")
    if draws["out_of_order"] < rates["out_of_order"] and len(calls) >= 2:
        a, b = calls[0], calls[-1]
        steps[a], steps[b] = steps[b], steps[a]
        applied.append("out_of_order")
    if draws["hallucination"] < rates["hallucination"]:
        final["text"] = final["text"] + " " + HALLUCINATIONS[int(pick * len(HALLUCINATIONS))]
        applied.append("hallucination")
    if draws["bad_citation"] < rates["bad_citation"] and final.get("citations"):
        final["citations"] = [*final["citations"], "kb-holiday-policy"]
        applied.append("bad_citation")
    if draws["missing_fact"] < rates["missing_fact"] and case["expected"].get("must_include"):
        fact = case["expected"]["must_include"][-1]
        final["text"] = final["text"].replace(fact, "the usual time")
        applied.append("missing_fact")

    if applied:
        case["tags"] = [*case["tags"], *(f"injected:{a}" for a in applied)]
    return case


def generate(profile: str) -> list[dict]:
    # Same case seed for every profile, so a case id means the same task in both files and
    # per-case comparisons are meaningful. Only the failure rates differ.
    case_rng = random.Random(7)
    cases = []
    for i in range(CASES_PER_PROFILE):
        case = TEMPLATES[i % len(TEMPLATES)](case_rng, i)
        cases.append(inject(case, random.Random(f"faults-{i}"), PROFILES[profile]))
    return cases


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for profile in PROFILES:
        name = "traces.jsonl" if profile == "baseline" else f"traces-{profile}.jsonl"
        lines = [json.dumps(c, ensure_ascii=False) for c in generate(profile)]
        (OUT / name).write_text("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} cases to data/{name}")


if __name__ == "__main__":
    main()
