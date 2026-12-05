"""Each metric on hand-built cases with a known right answer."""

from __future__ import annotations

import pytest

from agenteval.metrics import available, build
from agenteval.trace import Case


def make_case(steps, expected=None, task="Reset the password for avery@fernhill.example") -> Case:
    return Case.model_validate({"id": "t", "task": task, "expected": expected or {}, "steps": steps})


def score(metric: str, case: Case):
    return build([metric])[0].score(case)


CALL = {"type": "tool_call"}


def call(tool, result=None, **args):
    step = {**CALL, "tool": tool, "args": args}
    if result is not None:
        step["result"] = result
    return step


def final(text, citations=()):
    return {"type": "final", "text": text, "citations": list(citations)}


def docs(*pairs):
    return {"type": "retrieval", "query": "q", "documents": [{"id": i, "text": t} for i, t in pairs]}


EXPECTED_TWO = {
    "calls": [{"tool": "get_user", "args": {"email": "a@x.io"}}, {"tool": "reset_password", "args": {"user_id": "u1"}}]
}


class TestToolCallAccuracy:
    def test_perfect(self):
        case = make_case([call("get_user", email="A@X.io "), call("reset_password", user_id="u1")], EXPECTED_TWO)
        assert score("tool_call_accuracy", case).value == 1.0  # case and whitespace are forgiven

    def test_wrong_argument_names_the_field(self):
        case = make_case([call("get_user", email="a@x.io"), call("reset_password", user_id="u9")], EXPECTED_TWO)
        s = score("tool_call_accuracy", case)
        assert s.value == 0.5
        assert s.reasons == ["reset_password: 'user_id'='u9', expected 'u1'"]

    def test_extra_call_costs_precision(self):
        case = make_case(
            [call("get_user", email="a@x.io"), call("search_kb", query="x"), call("reset_password", user_id="u1")],
            EXPECTED_TWO,
        )
        s = score("tool_call_accuracy", case)
        assert s.value == pytest.approx(0.8)  # P=2/3, R=1
        assert "unexpected call search_kb" in s.reasons

    def test_unlisted_args_are_ignored(self):
        case = make_case([call("search_kb", query="anything", top=5)], {"calls": [{"tool": "search_kb"}]})
        assert score("tool_call_accuracy", case).value == 1.0

    def test_calls_when_none_expected(self):
        case = make_case([call("search_kb")], {"must_include": ["x"]})
        assert score("tool_call_accuracy", case).value == 0.0

    def test_not_applicable_without_calls(self):
        assert not score("tool_call_accuracy", make_case([final("hi")])).applicable


class TestTrajectory:
    def test_order_matters(self):
        case = make_case([call("reset_password", user_id="u1"), call("get_user", email="a@x.io")], EXPECTED_TWO)
        s = score("trajectory", case)
        assert s.value == 0.5
        assert "expected get_user -> reset_password" in s.reasons[0]

    def test_unordered_mode(self):
        expected = {**EXPECTED_TWO, "ordered": False}
        case = make_case([call("reset_password", user_id="u1"), call("get_user", email="a@x.io")], expected)
        assert score("trajectory", case).value == 1.0

    def test_loops_lower_the_score(self):
        case = make_case(
            [call("get_user", email="a@x.io"), call("get_user", email="a@x.io"), call("reset_password", user_id="u1")],
            EXPECTED_TWO,
        )
        assert score("trajectory", case).value == pytest.approx(2 / 3, abs=1e-4)


class TestGroundedness:
    DOC = ("kb-1", "Passwords must be at least 14 characters long and resets take effect within 5 minutes.")

    def test_supported_answer(self):
        case = make_case([docs(self.DOC), final("Passwords must be at least 14 characters long.")])
        assert score("groundedness", case).value == 1.0

    def test_invented_number_is_unsupported_even_with_word_overlap(self):
        case = make_case([docs(self.DOC), final("Passwords must be at least 16 characters long.")])
        s = score("groundedness", case)
        assert s.value == 0.0
        assert s.reasons[0].startswith("unsupported: Passwords must be at least 16")

    def test_partial_support(self):
        text = "Passwords must be at least 14 characters long. The portal also accepts fingerprint enrollment."
        assert score("groundedness", make_case([docs(self.DOC), final(text)])).value == 0.5

    def test_tool_results_and_task_count_as_evidence(self):
        steps = [
            call("reset_password", user_id="u1", result={"status": "reset", "takes_effect": "within 5 minutes"}),
            final("I reset the password for avery@fernhill.example. It takes effect within 5 minutes."),
        ]
        assert score("groundedness", make_case(steps)).value == 1.0

    def test_cannot_stitch_a_claim_across_documents(self):
        steps = [
            docs(("a", "Laptops are refreshed every 36 months."), ("b", "Executives approve hardware requests.")),
            # Half the content words come from each document; neither one supports the claim alone.
            final("Executives approve hardware requests for laptops every 36 months."),
        ]
        assert score("groundedness", make_case(steps, task="question")).value == 0.0

    def test_short_fragments_are_not_judged(self):
        case = make_case([docs(self.DOC), final("Done! Passwords must be at least 14 characters long.")])
        assert score("groundedness", case).value == 1.0

    def test_not_applicable_without_evidence(self):
        assert not score("groundedness", make_case([final("Hello there, how can I help?")])).applicable


class TestCitationValidity:
    def test_valid_and_invalid(self):
        case = make_case([docs(("kb-1", "x")), final("y", citations=["kb-1", "kb-9"])])
        s = score("citation_validity", case)
        assert s.value == 0.5
        assert s.reasons == ["cites kb-9, which was never retrieved"]

    def test_retrieval_without_citation_scores_zero(self):
        assert score("citation_validity", make_case([docs(("kb-1", "x")), final("y")])).value == 0.0


class TestAnswerCorrectness:
    def test_required_and_forbidden(self):
        expected = {"must_include": ["14 characters", "5 minutes"], "must_not_include": ["temporary password is"]}
        text = "Use 14 characters. Your temporary password is hunter2."
        s = score("answer_correctness", make_case([final(text)], expected))
        assert s.value == pytest.approx(1 / 3, abs=1e-4)
        assert set(s.reasons) == {"missing: 5 minutes", "contains forbidden: temporary password is"}

    def test_no_final_answer(self):
        assert score("answer_correctness", make_case([call("x")], {"must_include": ["a"]})).value == 0.0


class TestEfficiency:
    def test_repeat_after_error_is_not_waste(self):
        steps = [{**call("get_ticket", ticket_id="1"), "error": "timeout"}, call("get_ticket", ticket_id="1")]
        s = score("efficiency", make_case(steps, {"calls": [{"tool": "get_ticket"}]}))
        assert "identical repeated" not in " ".join(s.reasons)
        assert s.value == 0.5  # still two calls for a one-call task

    def test_repeat_of_success_is_flagged(self):
        steps = [call("get_ticket", ticket_id="1"), call("get_ticket", ticket_id="1")]
        s = score("efficiency", make_case(steps, {"calls": [{"tool": "get_ticket"}]}))
        assert "1 identical repeated call(s)" in s.reasons


def test_registry_lists_every_metric_module():
    assert set(available()) == {
        "answer_correctness",
        "citation_validity",
        "efficiency",
        "groundedness",
        "tool_call_accuracy",
        "trajectory",
    }


def test_unknown_metric_is_a_clear_error():
    with pytest.raises(KeyError, match="unknown metric"):
        build(["nope"])
