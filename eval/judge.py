"""The judge: DeepEval metrics with Claude Haiku reading the reports. COSTS MONEY (a few dollars a full run).

Run from the project root, after a live Strata run and a live baseline run:
    python -m eval.judge --strata-run eval/runs/<when>-live --baseline-run eval/runs/<when>-baseline --live --confirm
    python -m eval.judge ... --show                 free: print the rubrics and the pairs that would be judged

Three measures, written to judge.json in the Strata run's folder:
    number accuracy   DeepEval FaithfulnessMetric: do the claims in Strata's findings agree with the facts Python
                      computed (the analysis tools' own summaries)? 24 clean reports
    insight quality   DeepEval G-Eval with the rubric below, 0 to 1: 24 clean reports
    Strata vs Claude  DeepEval Arena G-Eval on the 12 comparison datasets. The judge sees "Report A" and "Report B",
                      never which is Strata's, and every pair is judged twice with the order swapped: a win counts
                      only when both orders agree, otherwise it is a tie

Both reports are shown in the same four sections (target and problem type, findings, hypotheses, models), so the
judge compares content, not layout. Install the judge's packages with `pip install -r eval/requirements.txt`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

JUDGE_MODEL = "claude-haiku-5-5"  # a different, cheaper model than the one that wrote the reports

QUALITY_CRITERIA = (
    "Judge the data analysis report in 'actual output' as an experienced data scientist would. A good report: "
    "finds what genuinely matters in this dataset (data quality problems such as missing values, placeholders, "
    "duplicated or leaking columns, rare outcomes; strong relationships; unusual values); backs every finding "
    "with specific numbers; explains why each finding matters and what to do about it; puts the most important "
    "points first; picks a sensible target and problem type; and uses plain language a busy reader understands. "
    "Penalise vague, generic or padded statements and anything that looks unsupported."
)
QUALITY_STEPS = [
    "Check whether the findings are specific to this dataset and backed by numbers, not generic advice.",
    "Check whether data quality problems and risks to modelling (such as leaking columns) are pointed out.",
    "Check whether each finding says why it matters or what to do next, and the most important come first.",
    "Check whether the target, problem type, hypotheses and models fit the data described.",
    "Check whether the language is plain, clear and free of padding.",
]
ARENA_CRITERIA = (
    "Two data analysis reports were written about the same data file. Choose the report an experienced data "
    "scientist would rather receive before deciding what to do with the data: the one that finds more of what "
    "genuinely matters (data quality problems, leaking or duplicated columns, rare outcomes, strong "
    "relationships, unusual values), backs it with specific numbers, explains why it matters, picks a sensible "
    "target and models, and is clearer. Length alone is not a reason to prefer a report."
)
CONTESTANTS = ("Report A", "Report B")


# --- Both reports in the same four sections ---


def strata_text(report: dict) -> str:
    """Strata's public report as plain Markdown, in the baseline's four sections."""
    plan = report.get("plan") or {}
    target = plan.get("target_column")
    parts = ["## Target and problem type",
             (f"Target: {target}. " if target else "No target column. ")
             + f"Problem type: {plan.get('problem_type')}. {plan.get('rationale') or ''}".strip(),
             "", "## What is worth knowing", findings_text(report), "", "## Hypotheses to test"]
    suggestions = report.get("suggestions") or {}
    for h in suggestions.get("hypotheses", []):
        parts.append(f"{h['number']}. {h['statement']} Check: {h['how_to_check']}")
    parts += ["", "## Models to try"]
    for m in suggestions.get("models", []):
        parts.append(f"{m['number']}. {m['display_name']} ({m['class_name']}): {m['why']}")
    cautions = (suggestions.get("readiness") or {}).get("cautions", [])
    parts += [f"Caution: {c}" for c in cautions]
    return "\n".join(parts).strip() + "\n"


def findings_text(report: dict) -> str:
    """Everything the report's reader is told about the data: notes on reading the file, the "Spotted in your
    data" flags, then the insights (or the tools' own findings)."""
    lines = [f"- {note if isinstance(note, str) else json.dumps(note)}" for note in report.get("loading_notes") or []]
    lines += [f"- {flag['column']}: {flag['detail']}" for flag in (report.get("plan") or {}).get("flags", [])]
    lines += [f"**{i['headline']}** {i['detail']}" for i in report.get("insights", [])]
    lines += [f"- {f['text']}" for f in report.get("findings", [])]
    return "\n".join(lines)


def tool_facts(analysis: dict) -> list[str]:
    """The facts Python computed: each analysis tool's own summary, as Strata's insight writer received them."""
    return [t["summary"] for t in analysis["tool_results"]
            if t["success"] and t["tool_name"] in ("dataset_inspector", "missing_value_analyzer",
                                                    "correlation_analyzer", "outlier_analyzer")]


def task_input(file_name: str) -> str:
    return f"Analyse the data file {file_name} and write a report for a colleague deciding what to do next."


# --- The swap: a win needs both orders to agree ---


def verdict(first_winner: str, second_winner: str) -> str:
    """Strata was Report A in the first judging and Report B in the second."""
    first = "strata" if first_winner == "Report A" else "claude"
    second = "strata" if second_winner == "Report B" else "claude"
    return first if first == second else "tie"


# --- Running the metrics (DeepEval is imported only here, so the rest works without it) ---


def judge_model():
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.models import AnthropicModel

    from backend.config import MODEL_PRICES_PER_MILLION

    per_in, per_out = MODEL_PRICES_PER_MILLION[JUDGE_MODEL]
    return AnthropicModel(model=JUDGE_MODEL, cost_per_input_token=per_in / 1e6,
                          cost_per_output_token=per_out / 1e6)


def claude_findings(markdown: str) -> str:
    """Claude's findings section, the part that matches Strata's findings (not its hypotheses or models)."""
    match = re.search(r"## What is worth knowing\s*(.*?)(\n## |\Z)", markdown, flags=re.DOTALL)
    return match.group(1).strip() if match else markdown


def number_accuracy(model, file_name: str, findings: str, analysis: dict):
    """DeepEval FaithfulnessMetric: do the findings' claims agree with the numbers Python computed from the file?
    Both sides are checked against the same facts: the analysis tools' summaries of that file."""
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    faithfulness = FaithfulnessMetric(model=model, async_mode=False, include_reason=True)
    faithfulness.measure(LLMTestCase(input=task_input(file_name), actual_output=findings,
                                     retrieval_context=tool_facts(analysis)))
    return faithfulness


def score_report(model, file_name: str, report: dict, analysis: dict) -> dict:
    """Number accuracy and insight quality, each kept on its own: one failing never loses the other.
    A failed quality score is tried once more (the judge sometimes leaves out the score field)."""
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    scores, cost = {}, 0.0
    try:
        faithfulness = number_accuracy(model, file_name, findings_text(report), analysis)
        scores |= {"number_accuracy": round(faithfulness.score, 3), "number_accuracy_reason": faithfulness.reason}
        cost += faithfulness.evaluation_cost or 0
    except Exception as error:  # recorded, never stops the rest
        scores["number_accuracy_error"] = f"{type(error).__name__}: {str(error)[:200]}"
    for attempt in range(2):
        quality = GEval(name="Insight quality", criteria=QUALITY_CRITERIA, evaluation_steps=QUALITY_STEPS,
                        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
                        model=model, async_mode=False)
        try:
            quality.measure(LLMTestCase(input=task_input(file_name), actual_output=strata_text(report)))
            scores |= {"insight_quality": round(quality.score, 3), "insight_quality_reason": quality.reason,
                       "insight_quality_attempts": attempt + 1}
            scores.pop("insight_quality_error", None)
            break
        except Exception as error:
            scores["insight_quality_error"] = f"{type(error).__name__}: {str(error)[:200]}"
        finally:
            cost += quality.evaluation_cost or 0
    scores["judge_cost_usd"] = round(cost, 4)
    return scores


def compare(model, file_name: str, strata: str, claude: str) -> dict:
    from deepeval.metrics import ArenaGEval
    from deepeval.test_case import ArenaTestCase, Contestant, LLMTestCase, SingleTurnParams

    def judge_once(report_a: str, report_b: str) -> tuple[str, str, float]:
        metric = ArenaGEval(name="Better report", criteria=ARENA_CRITERIA, model=model, async_mode=False,
                            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT])
        case = ArenaTestCase(contestants=[
            Contestant(name=CONTESTANTS[0], test_case=LLMTestCase(input=task_input(file_name), actual_output=report_a)),
            Contestant(name=CONTESTANTS[1], test_case=LLMTestCase(input=task_input(file_name), actual_output=report_b)),
        ])
        winner = metric.measure(case)
        return winner, metric.reason, metric.evaluation_cost or 0

    first, first_reason, cost_1 = judge_once(strata, claude)  # Strata is A
    second, second_reason, cost_2 = judge_once(claude, strata)  # Strata is B
    return {"first_winner": first, "second_winner": second, "result": verdict(first, second),
            "first_reason": first_reason, "second_reason": second_reason,
            "judge_cost_usd": round(cost_1 + cost_2, 4)}


# --- The run ---


def load_pairs(strata_run: Path, baseline_run: Path | None) -> tuple[list[dict], list[dict]]:
    """Clean Strata reports to score, and comparison pairs (Strata report + baseline report) to judge."""
    run = json.loads((strata_run / "run.json").read_text(encoding="utf-8"))
    baseline = {}
    if baseline_run:
        for r in json.loads((baseline_run / "baseline.json").read_text(encoding="utf-8"))["results"]:
            if r["status"] == "done":
                baseline[r["slug"]] = (baseline_run / f"{r['slug']}.md").read_text(encoding="utf-8")
    reports, pairs = [], []
    for upload in run["uploads"]:
        if upload["group"] != "clean" or upload["status"] != "done":
            continue
        folder = strata_run / "reports" / upload["report_id"]
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        analysis = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
        item = {"slug": upload["name"], "file": upload["file"], "report": report, "analysis": analysis}
        reports.append(item)
        if upload["name"] in baseline:
            pairs.append({**item, "claude": baseline[upload["name"]]})
    return reports, pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Judge Strata's reports with DeepEval and Claude Haiku.")
    parser.add_argument("--strata-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--show", action="store_true", help="print the rubrics and what would be judged; free")
    parser.add_argument("--live", action="store_true", help="real judge calls (needs --confirm): costs money")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--retry-failed", action="store_true",
                        help="score again only the Strata reports whose scores failed; keeps everything else")
    args = parser.parse_args(argv)

    reports, pairs = load_pairs(args.strata_run, args.baseline_run)
    print(f"{len(reports)} Strata reports to score; {len(pairs)} Strata-vs-Claude pairs, each judged twice")
    if args.show or not args.live:
        print(f"\nJudge: {JUDGE_MODEL}\n\nQUALITY RUBRIC\n{QUALITY_CRITERIA}\n\nCOMPARISON RUBRIC\n{ARENA_CRITERIA}")
        return 0 if args.show else 1
    if not args.confirm:
        print("Judging makes real Claude Haiku calls. Add --confirm to run it.")
        return 1

    model = judge_model()
    out = args.strata_run / "judge.json"
    if args.retry_failed:
        return retry_failed(model, reports, out)
    results = {"judge": JUDGE_MODEL, "reports": [], "pairs": []}
    for item in reports:
        try:
            scores = score_report(model, item["file"], item["report"], item["analysis"])
        except Exception as error:  # one failed judgement never stops the rest; it is recorded
            scores = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        results["reports"].append({"slug": item["slug"], **scores})
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{item['slug']:<24} accuracy {scores.get('number_accuracy')}  quality {scores.get('insight_quality')}")
    for pair in pairs:
        try:
            outcome = compare(model, pair["file"], strata_text(pair["report"]), pair["claude"])
            accuracy = number_accuracy(model, pair["file"], claude_findings(pair["claude"]), pair["analysis"])
            outcome |= {"claude_number_accuracy": round(accuracy.score, 3),
                        "claude_number_accuracy_reason": accuracy.reason}
            outcome["judge_cost_usd"] = round(outcome["judge_cost_usd"] + (accuracy.evaluation_cost or 0), 4)
        except Exception as error:
            outcome = {"result": "error", "error": f"{type(error).__name__}: {str(error)[:200]}"}
        results["pairs"].append({"slug": pair["slug"], **outcome})
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{pair['slug']:<24} {outcome['result']}  Claude accuracy {outcome.get('claude_number_accuracy')}")

    results["summary"] = summarise(results)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
    return 0


def missing_scores(entry: dict) -> bool:
    return "number_accuracy" not in entry or "insight_quality" not in entry


def retry_failed(model, reports: list[dict], out: Path) -> int:
    """Score again the reports with a missing score; the blind comparison and every other score are kept."""
    results = json.loads(out.read_text(encoding="utf-8"))
    by_slug = {item["slug"]: item for item in reports}
    redo = [i for i, entry in enumerate(results["reports"]) if missing_scores(entry)]
    print(f"{len(redo)} reports to score again")
    for i in redo:
        entry = results["reports"][i]
        item = by_slug[entry["slug"]]
        scores = score_report(model, item["file"], item["report"], item["analysis"])
        scores["judge_cost_usd"] = round(scores["judge_cost_usd"] + entry.get("judge_cost_usd", 0), 4)
        results["reports"][i] = {"slug": entry["slug"], "rescored": True, **scores}
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{entry['slug']:<24} accuracy {scores.get('number_accuracy')}  quality {scores.get('insight_quality')}")
    results["summary"] = summarise(results)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
    return 0


def summarise(results: dict) -> dict:
    accurate = [r for r in results["reports"] if "number_accuracy" in r]
    rated = [r for r in results["reports"] if "insight_quality" in r]
    strata_accuracy = {r["slug"]: r["number_accuracy"] for r in accurate}
    claude_accuracy = {p["slug"]: p["claude_number_accuracy"] for p in results["pairs"] if "claude_number_accuracy" in p}
    both = sorted(set(strata_accuracy) & set(claude_accuracy))  # only files both sides have a score for
    judged = [p for p in results["pairs"] if p["result"] in ("strata", "claude", "tie")]
    mean = lambda values: round(sum(values) / len(values), 3) if values else None  # noqa: E731
    return {
        "number_accuracy_mean": mean([r["number_accuracy"] for r in accurate]),
        "number_accuracy_reports": len(accurate),
        "insight_quality_mean": mean([r["insight_quality"] for r in rated]),
        "insight_quality_reports": len(rated),
        "reports_with_a_missing_score": sum(missing_scores(r) for r in results["reports"]),
        "number_accuracy_compared": {
            "files": len(both),
            "strata_mean": mean([strata_accuracy[s] for s in both]),
            "claude_mean": mean([claude_accuracy[s] for s in both]),
        },
        "strata_wins": sum(p["result"] == "strata" for p in judged),
        "claude_wins": sum(p["result"] == "claude" for p in judged),
        "ties": sum(p["result"] == "tie" for p in judged),
        "pairs_judged": len(judged),
        "judge_cost_usd": round(sum(r.get("judge_cost_usd", 0) for r in results["reports"] + results["pairs"]), 4),
    }


if __name__ == "__main__":
    sys.exit(main())
