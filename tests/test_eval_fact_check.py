"""Tests for eval/fact_check.py with a fake client: nothing is sent."""

import json
from types import SimpleNamespace as NS

from eval import fact_check as FC

FACTS = [{"id": "missing-1", "kind": "missing", "statement": "CO(GT) is 17.99% missing"},
         {"id": "skew-2", "kind": "skew", "statement": "T is long-tailed"}]
REPORT = "## What is worth knowing\n**The code -200 marks 18.0% of CO.** It means missing."


def answer(*verdicts):
    return FC.Answer(verdicts=[FC.Verdict(id=i, stated=s, quote=q) for i, s, q in verdicts])


def test_a_yes_counts_only_with_a_quote_that_is_in_the_report():
    rows = FC.checked(answer(("missing-1", True, "The code -200 marks 18.0% of CO."), ("skew-2", True, "T is skewed")),
                      FACTS, REPORT)
    assert rows[0]["counts"] is True  # quote found, despite the ** marks in the report
    assert rows[1]["judge_said"] is True and rows[1]["counts"] is False  # invented quote: not counted


def test_a_fact_the_judge_skipped_counts_as_not_stated():
    rows = FC.checked(answer(("missing-1", False, "")), FACTS, REPORT)
    assert [r["counts"] for r in rows] == [False, False] and rows[1]["answered"] is False


def test_fault_copies_are_checked_for_their_planted_problem_only():
    facts = FC.facts_for("fault-08-bike-dates")
    assert facts == [{"id": "planted", "kind": "date_order", "statement": "dteday is written day first (dd/mm/yyyy)"}]


def test_the_prompt_never_says_whose_report_it_is():
    text = FC.SYSTEM_PROMPT + FC.USER_PROMPT
    assert "Strata" not in text and "Claude" not in text


class FakeClient:
    def __init__(self, texts):
        self.texts, self.requests = list(texts), []
        self.messages = NS(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        return NS(model="claude-haiku-5-5", usage=NS(input_tokens=1000, output_tokens=200),
                  content=[NS(type="thinking"), NS(type="text", text=self.texts.pop(0))])


def test_a_malformed_answer_is_retried_once_with_a_correction():
    good = json.dumps({"verdicts": [{"id": "missing-1", "stated": False, "quote": ""}]})
    client = FakeClient(["not json", good])
    result, usage = FC.ask(client, "data.csv", FACTS, REPORT)
    assert result.verdicts[0].id == "missing-1" and len(client.requests) == 2
    assert client.requests[1]["messages"][-1]["role"] == "user"
    assert client.requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert usage["cost_usd"] == round(2 * (1000 * 0.10 + 200 * 0.50) / 1e6, 10)


def test_the_summary_compares_both_sides_on_the_same_facts():
    row = lambda counts: {"counts": counts, "judge_said": counts, "answered": True}  # noqa: E731
    files = [{"group": "clean", "strata": [row(True), row(True)], "claude": [row(True), row(False)], "cost_usd": 0.01},
             {"group": "fault", "strata": [row(True)], "claude": [row(False)], "cost_usd": 0.01}]
    s = FC.summarise(files)
    assert s["must_find"]["strata"]["n"] == 2 and s["must_find"]["claude"]["n"] == 1
    assert s["fault_detection"]["claude"] == {"n": 0, "of": 1, "pct": 0.0}


def test_without_live_and_confirm_nothing_is_sent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(FC, "load_reports", lambda strata, baseline: [])
    args = ["--strata-run", str(tmp_path), "--baseline-run", str(tmp_path)]
    assert FC.main(args) == 1 and FC.main(args + ["--live"]) == 1
    assert "Add --confirm" in capsys.readouterr().out
