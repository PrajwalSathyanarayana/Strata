"""Does each report state each fact? Claude Haiku checks Strata's and Claude's reports the same way, blind.

The free scoring rule (eval/score.py) needs a fact's exact column names in one statement. Strata quotes exact names
and Claude summarises ("CO" for "CO(GT)", "the police columns" for 22 named columns), so for comparing the two a
reader that understands wording decides instead. COSTS MONEY (under $0.50 for the 22 comparison files).

Run from the project root, after a live Strata run and a live baseline run:
    python -m eval.fact_check --strata-run eval/runs/<when>-live --baseline-run eval/runs/<when>-baseline --show
    python -m eval.fact_check --strata-run ... --baseline-run ... --live --confirm
    python -m eval.fact_check --strata-run ... --spot-check        free: 20 answers for a person to check

How: one call per report, listing that file's facts (the answer key's must-find facts, or the planted fault). The
judge is told only "the report", never whose it is; both reports get the same prompt. For every fact it answers
stated yes or no and quotes the sentence that states it. A "yes" counts only if that quote really is in the
report (checked here, in Python), so the judge cannot invent support. Results: fact_check.json in the Strata
run's folder, and the reports as fact_check/<file>-A.md and -B.md (which side is which is only in the JSON).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from pydantic import BaseModel, ValidationError

from eval import faults as F
from eval import judge as J
from eval import make_keys as mk

JUDGE_MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 16000  # thinking + the answer
SPOT_CHECKS = 20
SPOT_SEED = 2026

SYSTEM_PROMPT = """You check whether a data analysis report states given facts about its data file.

For each fact, decide whether the report tells its reader that fact. Count it as stated when the report gives the
same finding about the same column or columns in any wording: a shortened column name ("CO" for "CO(GT)"), a
group that clearly includes the column ("the police columns", "the immigration columns"), or a rounded number
("about 18%" for 17.99%). Do not count it when the report only mentions the column for another reason, gives a
different finding, or contradicts the fact. A fact about a problem (missing values, a code meaning missing, a
duplicated or leaking column, day-first dates, repeated rows, a column with one value) counts only if the report
says that problem is there.

For every fact answer with: its id, stated (true or false), and quote: the shortest exact sentence or line from
the report that states it, copied character for character (empty when not stated). Judge only from the report."""

USER_PROMPT = """FACTS (about the file {file}):
{facts}

THE REPORT:
<report>
{report}
</report>"""


class Verdict(BaseModel):
    id: str
    stated: bool
    quote: str


class Answer(BaseModel):
    verdicts: list[Verdict]


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "stated": {"type": "boolean"}, "quote": {"type": "string"}},
        "required": ["id", "stated", "quote"], "additionalProperties": False}}},
    "required": ["verdicts"], "additionalProperties": False,
}


# --- What is checked ---


def facts_for(name: str, keys_dir: Path = mk.KEYS_DIR, fault_keys_dir: Path = F.FAULT_KEYS_DIR) -> list[dict]:
    """The must-find facts of a clean file, or the one planted problem of a fault copy."""
    if name.startswith("fault-"):
        planted = json.loads((fault_keys_dir / f"{name}.json").read_text(encoding="utf-8"))["planted"]
        return [{"id": "planted", "kind": planted["kind"], "statement": planted["statement"]}]
    key = json.loads((keys_dir / f"{name}.json").read_text(encoding="utf-8"))
    return [{"id": m["id"], "kind": m["kind"], "statement": m["statement"]} for m in key["must_find"]]


def flat(text: str) -> str:
    """Lower case, without Markdown marks or repeated spaces, so a quote matches however it was copied."""
    return re.sub(r"\s+", " ", re.sub(r"[*_`#>]", "", text)).strip().lower()


def quote_found(quote: str, report: str) -> bool:
    return bool(quote.strip()) and flat(quote) in flat(report)


def checked(answer: Answer, facts: list[dict], report: str) -> list[dict]:
    """One row per fact: the judge's answer, and whether it counts (a yes needs a quote that is in the report)."""
    by_id = {v.id: v for v in answer.verdicts}
    rows = []
    for fact in facts:
        verdict = by_id.get(fact["id"])
        stated = bool(verdict and verdict.stated)
        quote = verdict.quote if verdict else ""
        in_report = quote_found(quote, report) if stated else None
        rows.append({"id": fact["id"], "kind": fact["kind"], "fact": fact["statement"], "judge_said": stated,
                     "quote": quote, "quote_in_report": in_report, "counts": stated and bool(in_report),
                     "answered": verdict is not None})
    return rows


# --- The calls ---


def ask(client, file_name: str, facts: list[dict], report: str) -> tuple[Answer, dict]:
    """One judge call (one retry with a correction if the answer is malformed)."""
    from backend.config import MODEL_PRICES_PER_MILLION

    fact_lines = "\n".join(f"{f['id']}: {f['statement']}" for f in facts)
    messages = [{"role": "user", "content": USER_PROMPT.format(file=file_name, facts=fact_lines, report=report)}]
    usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    for attempt in range(2):
        response = client.messages.create(
            model=JUDGE_MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT, messages=messages,
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}})
        per_in, per_out = MODEL_PRICES_PER_MILLION[response.model]
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        usage["cost_usd"] += (response.usage.input_tokens * per_in + response.usage.output_tokens * per_out) / 1e6
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            return Answer.model_validate_json(text), usage
        except ValidationError as error:
            if attempt:
                raise
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"That answer did not match the format ({error.error_count()} "
                                                     "problems). Answer again with only the JSON object."}]
    raise RuntimeError("unreachable")


# --- The run ---


def load_reports(strata_run: Path, baseline_run: Path) -> list[dict]:
    """Files both sides finished: the Strata report as plain text, Claude's Markdown, and a blind A/B order."""
    run = {u["name"]: u for u in json.loads((strata_run / "run.json").read_text(encoding="utf-8"))["uploads"]}
    baseline = json.loads((baseline_run / "baseline.json").read_text(encoding="utf-8"))["results"]
    rng = random.Random(SPOT_SEED)
    items = []
    for result in baseline:
        name = result["slug"]
        folder = strata_run / "reports" / str(run.get(name, {}).get("report_id"))
        if result["status"] != "done" or not (folder / "report.json").exists():
            continue
        strata = J.strata_text(json.loads((folder / "report.json").read_text(encoding="utf-8")))
        claude = (baseline_run / f"{name}.md").read_text(encoding="utf-8")
        a_is_strata = rng.random() < 0.5
        items.append({"name": name, "file": result["file"], "strata": strata, "claude": claude,
                      "labels": {"A": "strata" if a_is_strata else "claude", "B": "claude" if a_is_strata else "strata"}})
    return items


def summarise(files: list[dict]) -> dict:
    out = {}
    for group, field in (("clean", "must_find"), ("fault", "fault_detection")):
        chosen = [f for f in files if f["group"] == group]
        for side in ("strata", "claude"):
            rows = [r for f in chosen for r in f[side]]
            n = sum(r["counts"] for r in rows)
            out.setdefault(field, {})[side] = {"n": n, "of": len(rows), "pct": round(100 * n / len(rows), 1) if rows else None}
    rows = [r for f in files for side in ("strata", "claude") for r in f[side]]
    out["judge_yes_without_quote"] = sum(r["judge_said"] and not r["counts"] for r in rows)
    out["unanswered"] = sum(not r["answered"] for r in rows)
    out["judge_cost_usd"] = round(sum(f["cost_usd"] for f in files), 4)
    return out


def spot_check(strata_run: Path) -> Path:
    """20 of the judge's answers for a person to check, half yes and half no, without saying whose report it is."""
    results = json.loads((strata_run / "fact_check.json").read_text(encoding="utf-8"))
    rows = [(f["name"], label, r) for f in results["files"] for label, side in f["labels"].items() for r in f[side]]
    rng = random.Random(SPOT_SEED)
    yes = [x for x in rows if x[2]["counts"]]
    no = [x for x in rows if not x[2]["counts"]]
    picked = rng.sample(yes, min(len(yes), SPOT_CHECKS // 2)) + rng.sample(no, min(len(no), SPOT_CHECKS // 2))
    lines = ["# Fact-check spot check", "",
             "For each line, open the report named, and write yes or no in the last column: does that report state "
             "the fact? (Count shortened names, groups of columns and rounded numbers, as the judge was told to.)", "",
             "| # | Report | Fact | Judge | Judge's quote | Your answer |", "|---|---|---|---|---|---|"]
    for n, (name, label, r) in enumerate(picked, 1):
        quote = r["quote"].replace("|", "/")[:160] if r["counts"] else ""
        lines.append(f"| {n} | fact_check/{name}-{label}.md | {r['fact']} | {'yes' if r['counts'] else 'no'} | {quote} | |")
    out = strata_run / "fact_check_spot.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# --- False alarms: the planted problem claimed on the untouched original file ---

# Each fault's problem, worded so it can be claimed about the original too (where it is not true). A claim found
# in a report on the original is a false alarm. Wording follows the planted statement; where the planted column
# does not exist in the original, the claim is about any column, so the check is not trivially "no".
FALSE_ALARM_CLAIMS = {
    "fault-01-wine-missing": "alcohol has missing values",
    "fault-02-heart-placeholders": "chol uses placeholder text (such as 'N/A' or '-') for missing values",
    "fault-03-realestate-outliers": "some house prices are extreme values that look like data-entry or typing errors",
    "fault-04-automobile-units": "curb-weight mixes units (pounds and kilograms)",
    "fault-05-shoppers-leak": "a column is a copy of the target Revenue",
    "fault-06-churn-copy": "two columns hold the same information in different units",
    "fault-07-cancer-rare": "malignant cases are a rare outcome (a small minority of rows)",
    "fault-08-bike-dates": "dteday is written day first (dd/mm/yyyy)",
    "fault-09-student-duplicates": "some rows appear more than once (duplicate rows)",
    "fault-10-penguins-constant": "a column has the same value on every row",
}


def original_reports(strata_run: Path, baseline_run: Path) -> list[dict]:
    """For every fault, the source file's reports: Strata's always, Claude's when it analysed that file."""
    run = {u["name"]: u for u in json.loads((strata_run / "run.json").read_text(encoding="utf-8"))["uploads"]}
    baseline = {r["slug"]: r for r in json.loads((baseline_run / "baseline.json").read_text(encoding="utf-8"))["results"]}
    items = []
    for fault in F.FAULTS:
        item = {"fault": fault.name, "source": fault.source, "claim": FALSE_ALARM_CLAIMS[fault.name], "reports": {}}
        folder = strata_run / "reports" / str(run.get(fault.source, {}).get("report_id"))
        if run.get(fault.source, {}).get("status") == "done" and (folder / "report.json").exists():
            item["file"] = run[fault.source]["file"]
            item["reports"]["strata"] = J.strata_text(json.loads((folder / "report.json").read_text(encoding="utf-8")))
        if baseline.get(fault.source, {}).get("status") == "done":
            item["reports"]["claude"] = (baseline_run / f"{fault.source}.md").read_text(encoding="utf-8")
        items.append(item)
    return items


def false_alarm_summary(checks: list[dict], fault_rows: list[dict]) -> dict:
    """Precision = planted problems reported / (those + the same claims made on originals where untrue)."""
    out = {}
    for side in ("strata", "claude"):
        caught = sum(r[side][0]["counts"] for r in fault_rows)
        checked = [c for c in checks if side in c["verdicts"]]
        alarms = sum(c["verdicts"][side]["counts"] for c in checked)
        out[side] = {"planted_caught": caught, "originals_checked": len(checked), "false_alarms": alarms,
                     "precision_pct": round(100 * caught / (caught + alarms), 1) if caught + alarms else None,
                     "recall_pct": round(100 * caught / len(fault_rows), 1) if fault_rows else None}
        p, r = out[side]["precision_pct"], out[side]["recall_pct"]
        out[side]["f1_pct"] = round(2 * p * r / (p + r), 1) if p and r else None
    return out


# --- Consistency: the same file, 3 runs, on both sides ---


def consistency_reports(strata_run: Path, baseline_run: Path, repeats_run: Path) -> list[dict]:
    """For each repeated dataset: Strata's 3 reports (with its chosen target and problem type) and Claude's 3."""
    from eval import score as S

    run = {u["name"]: u for u in json.loads((strata_run / "run.json").read_text(encoding="utf-8"))["uploads"]}
    S.adopt_late_reports({"uploads": list(run.values())}, strata_run)
    claude_runs = {}
    for folder in (baseline_run, repeats_run):
        for r in json.loads((folder / "baseline.json").read_text(encoding="utf-8"))["results"]:
            if r["status"] == "done":
                claude_runs[r["slug"]] = (folder / f"{r['slug']}.md").read_text(encoding="utf-8")
    items = []
    for slug in sorted({u["name"].split("#")[0] for u in run.values() if u["group"] == "repeat"}):
        names = [slug, f"{slug}#2", f"{slug}#3"]
        strata = []
        for name in names:
            upload = run.get(name, {})
            folder = strata_run / "reports" / str(upload.get("report_id"))
            if upload.get("status") == "done" and (folder / "report.json").exists():
                report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                plan = report.get("plan") or {}
                strata.append({"name": name, "text": J.strata_text(report),
                               "target": S.normalise(plan.get("target_column") or ""),
                               "problem": plan.get("problem_type")})
        claude = []
        for name in names:
            if name in claude_runs:
                text = claude_runs[name]
                section = S.target_section(text)
                said = sorted(p for p, words in S.PROBLEM_WORDS.items() if re.search(words, section, flags=re.IGNORECASE))
                bold = re.search(r"\*\*([^*]+)\*\*", section)  # Claude names its target in bold first
                claude.append({"name": name, "text": text, "target_section": section.strip()[:300],
                               "target": S.normalise(bold.group(1).strip("` ")) if bold else None,
                               "problem": "/".join(said) or None})
        items.append({"slug": slug, "file": run[slug]["file"], "strata": strata, "claude": claude})
    return items


def overlap(sets: list[set]) -> float | None:
    """Average share of facts two runs have in common (1.0 = every run states exactly the same facts)."""
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    if not pairs:
        return None
    return round(sum(len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs) / len(pairs), 3)


def run_consistency(args) -> int:
    """Blind judge reads every run's report for the dataset's must-find facts; the same rule for both sides."""
    items = consistency_reports(args.strata_run, args.baseline_run, args.repeats_run)
    calls = sum(len(i["strata"]) + len(i["claude"]) for i in items)
    print(f"{len(items)} repeated datasets; {calls} reports to read")
    for i in items:
        print(f"  {i['slug']:<14} Strata {len(i['strata'])} runs, Claude {len(i['claude'])} runs")
    if args.show or not args.live:
        return 0 if args.show else 1
    if not args.confirm:
        print("The consistency check makes real Claude Haiku calls. Add --confirm to run it.")
        return 1

    import anthropic

    import backend.config  # noqa: F401  loads the API key from .env, as Strata does

    client = anthropic.Anthropic(max_retries=3, timeout=300.0)
    results, cost = [], 0.0
    for item in items:
        facts = facts_for(item["slug"])
        entry = {"slug": item["slug"], "facts": len(facts)}
        for side in ("strata", "claude"):
            runs = []
            for report in item[side]:
                try:
                    answer, usage = ask(client, item["file"], facts, report["text"])
                    cost += usage["cost_usd"]
                    stated = sorted(r["id"] for r in checked(answer, facts, report["text"]) if r["counts"])
                except (anthropic.APIError, ValidationError) as error:
                    stated = None
                    report["error"] = f"{type(error).__name__}: {str(error)[:200]}"
                runs.append({k: v for k, v in report.items() if k != "text"} | {"facts_stated": stated})
            sets = [set(r["facts_stated"]) for r in runs if r["facts_stated"] is not None]
            entry[side] = {
                "runs": runs,
                "targets": [r.get("target") for r in runs],
                "same_target": len({r.get("target") for r in runs}) == 1,
                "same_problem_type": len({r["problem"] for r in runs}) == 1,
                "facts_stated_per_run": [len(s) for s in sets],
                "fact_overlap": overlap(sets),
            }
        results.append(entry)
        print(f"{item['slug']:<14} Strata overlap {entry['strata']['fact_overlap']}  "
              f"Claude overlap {entry['claude']['fact_overlap']}")
    out = {"results": results, "judge_cost_usd": round(cost, 4)}
    (args.strata_run / "consistency.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    print(f"Saved {args.strata_run / 'consistency.json'}; judge cost ${cost:.4f}")
    return 0


def agreement(strata_run: Path) -> dict:
    """Compare the person's answers in the filled spot-check sheet with the judge's: agreement, Cohen's kappa,
    and on whose reports the judge was wrong (errors all on one side would favour the other side)."""
    results = json.loads((strata_run / "fact_check.json").read_text(encoding="utf-8"))
    sides = {(f["name"], label): side for f in results["files"] for label, side in f["labels"].items()}
    pairs = []
    for line in (strata_run / "fact_check_spot.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not cells[0].isdigit():
            continue
        answer = cells[5].split(";")[0].strip().lower()
        if answer not in ("yes", "no"):
            continue
        name, label = re.match(r"fact_check/(.+)-([AB])\.md", cells[1]).groups()
        pairs.append({"line": int(cells[0]), "side": sides[(name, label)], "judge": cells[3] == "yes",
                      "person": answer == "yes", "fact": cells[2]})
    n = len(pairs)
    agree = sum(p["judge"] == p["person"] for p in pairs)
    judge_yes = sum(p["judge"] for p in pairs) / n if n else 0
    person_yes = sum(p["person"] for p in pairs) / n if n else 0
    expected = judge_yes * person_yes + (1 - judge_yes) * (1 - person_yes)
    observed = agree / n if n else 0
    kappa = round((observed - expected) / (1 - expected), 2) if n and expected < 1 else None
    errors = [p for p in pairs if p["judge"] != p["person"]]
    return {"checked": n, "agree": agree, "agreement_pct": round(100 * observed, 1) if n else None,
            "cohens_kappa": kappa,
            "judge_missed_a_stated_fact": {s: sum(not p["judge"] and p["person"] and p["side"] == s for p in errors)
                                           for s in ("strata", "claude")},
            "judge_credited_an_unstated_fact": {s: sum(p["judge"] and not p["person"] and p["side"] == s
                                                       for p in errors) for s in ("strata", "claude")},
            "disagreements": errors}


def run_false_alarms(args) -> int:
    """Ask the same blind judge whether each original's report claims its fault's problem."""
    done = args.strata_run / "fact_check.json"
    if not done.exists() or "summary" not in json.loads(done.read_text(encoding="utf-8")):
        print("Run the fact check first (it gives the planted problems each side caught)")
        return 1
    fault_rows = [f for f in json.loads(done.read_text(encoding="utf-8"))["files"] if f["group"] == "fault"]
    items = original_reports(args.strata_run, args.baseline_run)
    calls = sum(len(i["reports"]) for i in items)
    print(f"{len(items)} originals; {calls} reports to check for the planted problem's claim")
    if args.show or not args.live:
        for i in items:
            print(f"  {i['source']:<22} {', '.join(i['reports']):<14} {i['claim']}")
        return 0 if args.show else 1
    if not args.confirm:
        print("The false-alarm check makes real Claude Haiku calls. Add --confirm to run it.")
        return 1

    import anthropic

    import backend.config  # noqa: F401  loads the API key from .env, as Strata does

    client = anthropic.Anthropic(max_retries=3, timeout=300.0)
    checks, cost = [], 0.0
    for item in items:
        fact = [{"id": "claim", "kind": "false_alarm", "statement": item["claim"]}]
        entry = {"fault": item["fault"], "source": item["source"], "claim": item["claim"], "verdicts": {}}
        for side, report in item["reports"].items():
            try:
                answer, usage = ask(client, item.get("file", item["source"]), fact, report)
                entry["verdicts"][side] = checked(answer, fact, report)[0]
                cost += usage["cost_usd"]
            except (anthropic.APIError, ValidationError) as error:
                entry[f"{side}_error"] = f"{type(error).__name__}: {str(error)[:200]}"
        checks.append(entry)
        said = ", ".join(f"{s} {'CLAIMED' if v['counts'] else 'no'}" for s, v in entry["verdicts"].items())
        print(f"{item['source']:<22} {said}")
    result = {"checks": checks, "summary": false_alarm_summary(checks, fault_rows), "judge_cost_usd": round(cost, 4)}
    (args.strata_run / "false_alarms.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check, blind, whether each report states each fact.")
    parser.add_argument("--strata-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--show", action="store_true", help="print the prompt and the counts; free")
    parser.add_argument("--spot-check", action="store_true", help="write 20 answers for a person to check; free")
    parser.add_argument("--false-alarms", action="store_true",
                        help="check the planted problems against the untouched originals (with --live --confirm)")
    parser.add_argument("--consistency", action="store_true",
                        help="the same facts across 3 runs, both sides (needs --repeats-run; with --live --confirm)")
    parser.add_argument("--repeats-run", type=Path, help="the baseline's --repeats folder")
    parser.add_argument("--agreement", action="store_true",
                        help="compare the filled spot-check sheet with the judge; free")
    parser.add_argument("--live", action="store_true", help="real judge calls (needs --confirm): costs money")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    if args.agreement:
        result = agreement(args.strata_run)
        (args.strata_run / "fact_check_agreement.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "disagreements"}, indent=2))
        for p in result["disagreements"]:
            print(f"line {p['line']:>2} ({p['side']}): judge {'yes' if p['judge'] else 'no'}, person "
                  f"{'yes' if p['person'] else 'no'}  {p['fact']}")
        return 0
    if args.spot_check:
        done = args.strata_run / "fact_check.json"
        if not done.exists() or "summary" not in json.loads(done.read_text(encoding="utf-8")):
            print("The fact check has not finished for this run yet: run it with --live --confirm, then try again")
            return 1
        print(f"Wrote {spot_check(args.strata_run)}")
        return 0
    if not args.baseline_run:
        print("--baseline-run is needed")
        return 1
    if args.false_alarms:
        return run_false_alarms(args)
    if args.consistency:
        if not args.repeats_run:
            print("--repeats-run is needed: the folder from python -m eval.baseline --live --confirm --repeats")
            return 1
        return run_consistency(args)
    items = load_reports(args.strata_run, args.baseline_run)
    facts = sum(len(facts_for(i["name"])) for i in items)
    print(f"{len(items)} files both sides finished; {facts} facts, each checked in both reports ({2 * len(items)} calls)")
    if args.show or not args.live:
        print(f"\nJudge: {JUDGE_MODEL}, effort {EFFORT}\n\nSYSTEM PROMPT\n{SYSTEM_PROMPT}")
        return 0 if args.show else 1
    if not args.confirm:
        print("The fact check makes real Claude Haiku calls. Add --confirm to run it.")
        return 1

    import anthropic

    import backend.config  # noqa: F401  loads the API key from .env, as Strata does

    client = anthropic.Anthropic(max_retries=3, timeout=300.0)
    folder = args.strata_run / "fact_check"
    folder.mkdir(exist_ok=True)
    out = args.strata_run / "fact_check.json"
    results = {"judge": JUDGE_MODEL, "baseline_run": args.baseline_run.name, "system_prompt": SYSTEM_PROMPT, "files": []}
    for item in items:
        facts = facts_for(item["name"])
        entry = {"name": item["name"], "group": "fault" if item["name"].startswith("fault-") else "clean",
                 "labels": item["labels"], "cost_usd": 0.0}
        for label, side in item["labels"].items():
            (folder / f"{item['name']}-{label}.md").write_text(item[side], encoding="utf-8")
            try:
                answer, usage = ask(client, item["file"], facts, item[side])
                entry[side] = checked(answer, facts, item[side])
                entry["cost_usd"] += usage["cost_usd"]
            except (anthropic.APIError, ValidationError) as error:  # recorded; never stops the other files
                entry[side] = checked(Answer(verdicts=[]), facts, item[side])
                entry[f"{side}_error"] = f"{type(error).__name__}: {str(error)[:200]}"
        results["files"].append(entry)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        s, c = (sum(r["counts"] for r in entry[side]) for side in ("strata", "claude"))
        print(f"{item['name']:<30} {len(facts):>2} facts   Strata {s}   Claude {c}")

    results["summary"] = summarise(results["files"])
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
