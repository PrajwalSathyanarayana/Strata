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


def test_fault_copies_are_checked_for_their_planted_problem_only(tmp_path):
    # The real answer keys stay local, so this test writes its own fault key
    planted = {"kind": "date_order", "statement": "dteday is written day first (dd/mm/yyyy)"}
    (tmp_path / "fault-08-bike-dates.json").write_text(json.dumps({"planted": planted}), encoding="utf-8")
    facts = FC.facts_for("fault-08-bike-dates", fault_keys_dir=tmp_path)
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


def test_agreement_reads_the_filled_sheet_and_says_whose_reports_the_judge_got_wrong(tmp_path):
    files = [{"name": "adult", "labels": {"A": "claude", "B": "strata"}}]
    (tmp_path / "fact_check.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    (tmp_path / "fact_check_spot.md").write_text(
        "| # | Report | Fact | Judge | Judge's quote | Your answer |\n|---|---|---|---|---|---|\n"
        "| 1 | fact_check/adult-B.md | ? marks missing | yes | quote |yes; it says so|\n"
        "| 2 | fact_check/adult-A.md | occupation is 5.66% missing | no |  |yes|\n"
        "| 3 | fact_check/adult-A.md | age is skewed | no |  |no|\n"
        "| 4 | fact_check/adult-A.md | not filled in | no |  | |\n", encoding="utf-8")
    result = FC.agreement(tmp_path)
    assert (result["checked"], result["agree"], result["agreement_pct"]) == (3, 2, 66.7)
    assert result["judge_missed_a_stated_fact"] == {"strata": 0, "claude": 1}
    assert result["cohens_kappa"] == 0.4


def test_precision_counts_the_planted_problem_claimed_on_an_untouched_original_as_a_false_alarm():
    yes, no = {"counts": True}, {"counts": False}
    faults = [{"strata": [yes], "claude": [yes]}, {"strata": [yes], "claude": [no]}]
    checks = [{"verdicts": {"strata": no, "claude": yes}}, {"verdicts": {"strata": no}}]
    s = FC.false_alarm_summary(checks, faults)
    assert s["strata"] == {"planted_caught": 2, "originals_checked": 2, "false_alarms": 0,
                           "precision_pct": 100.0, "recall_pct": 100.0, "f1_pct": 100.0}
    assert s["claude"]["originals_checked"] == 1 and s["claude"]["precision_pct"] == 50.0


def test_every_fault_has_a_claim_to_check_on_its_original():
    assert set(FC.FALSE_ALARM_CLAIMS) == {f.name for f in FC.F.FAULTS}


def test_fact_overlap_is_1_when_every_run_states_the_same_facts():
    assert FC.overlap([{"a", "b"}, {"a", "b"}, {"a", "b"}]) == 1.0
    assert FC.overlap([{"a", "b"}, {"a"}, {"a", "b"}]) == round((0.5 + 1.0 + 0.5) / 3, 3)
    assert FC.overlap([{"a"}]) is None  # one run: nothing to compare
