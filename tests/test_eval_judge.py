"""Tests for eval/judge.py that need neither DeepEval calls nor a key: the blind swap and the report text."""

from eval import judge as J

REPORT = {
    "plan": {"target_column": "Survived", "problem_type": "classification", "rationale": "Who survived."},
    "insights": [{"headline": "Cabin is mostly empty", "detail": "687 of 891 rows (77.1%).",
                  "category": "data_quality"}],
    "findings": [],
    "suggestions": {
        "hypotheses": [{"number": 1, "statement": "Women survived more often.", "how_to_check": "Chi-square."}],
        "models": [{"number": 1, "display_name": "Random forest", "class_name": "RandomForestClassifier",
                    "why": "Mixed columns."}],
        "readiness": {"cautions": ["Name is an identifier."]},
    },
}


def test_a_win_needs_both_orders_to_agree():
    assert J.verdict("Report A", "Report B") == "strata"  # Strata won as A and as B
    assert J.verdict("Report B", "Report A") == "claude"
    assert J.verdict("Report A", "Report A") == "tie"  # the judge preferred whichever came first
    assert J.verdict("Report B", "Report B") == "tie"


def test_strata_s_report_uses_the_baseline_s_four_sections():
    text = J.strata_text(REPORT)
    for section in ("## Target and problem type", "## What is worth knowing", "## Hypotheses to test",
                    "## Models to try"):
        assert section in text
    assert "Target: Survived" in text and "RandomForestClassifier" in text and "Caution: Name" in text
    assert "Strata" not in text  # the judge must not see whose report it is


def test_the_judge_is_given_only_the_tools_facts():
    analysis = {"tool_results": [
        {"tool_name": "missing_value_analyzer", "success": True, "summary": "Cabin: 687 missing"},
        {"tool_name": "visualization_analyzer", "success": True, "summary": "chart list"},
        {"tool_name": "outlier_analyzer", "success": False, "summary": ""}]}
    assert J.tool_facts(analysis) == ["Cabin: 687 missing"]


def test_the_summary_counts_wins_ties_and_cost():
    results = {"reports": [{"slug": "a", "number_accuracy": 0.9, "insight_quality": 0.8, "judge_cost_usd": 0.01},
                           {"slug": "b", "number_accuracy": 1.0, "insight_quality_error": "no score",
                            "judge_cost_usd": 0.01}],
               "pairs": [{"slug": "a", "result": "strata", "claude_number_accuracy": 0.7, "judge_cost_usd": 0.02},
                         {"slug": "c", "result": "tie", "claude_number_accuracy": 0.5, "judge_cost_usd": 0.01},
                         {"slug": "d", "result": "error"}]}
    s = J.summarise(results)
    assert s["number_accuracy_reports"] == 2 and s["insight_quality_reports"] == 1
    assert s["reports_with_a_missing_score"] == 1
    # only file "a" has a score on both sides, so only "a" is compared
    assert s["number_accuracy_compared"] == {"files": 1, "strata_mean": 0.9, "claude_mean": 0.7}
    assert (s["strata_wins"], s["claude_wins"], s["ties"], s["pairs_judged"]) == (1, 0, 1, 2)
    assert s["judge_cost_usd"] == 0.05


def test_without_live_and_confirm_nothing_is_sent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(J, "load_pairs", lambda strata, baseline: ([], []))
    assert J.main(["--strata-run", str(tmp_path)]) == 1
    assert J.main(["--strata-run", str(tmp_path), "--live"]) == 1
    assert "Add --confirm" in capsys.readouterr().out


def test_claude_is_judged_on_its_findings_section_like_strata():
    md = "## Target and problem type\nSurvived.\n\n## What is worth knowing\n**Cabin** 77% missing.\n\n## Models to try\n1. X"
    assert J.claude_findings(md) == "**Cabin** 77% missing."
