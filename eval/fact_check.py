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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check, blind, whether each report states each fact.")
    parser.add_argument("--strata-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument("--show", action="store_true", help="print the prompt and the counts; free")
    parser.add_argument("--spot-check", action="store_true", help="write 20 answers for a person to check; free")
    parser.add_argument("--live", action="store_true", help="real judge calls (needs --confirm): costs money")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    if args.spot_check:
        print(f"Wrote {spot_check(args.strata_run)}")
        return 0
    if not args.baseline_run:
        print("--baseline-run is needed")
        return 1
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
