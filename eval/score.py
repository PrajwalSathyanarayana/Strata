"""Score a Strata run against the answer keys. Free: no AI is called here.

Run from the project root:
    python -m eval.score                         the latest Strata run in eval/runs/
    python -m eval.score --run eval/runs/<dir>   a chosen run

Writes scores.json in the run's folder and prints the summary. What is scored, on which uploads:
    reading      row count and missing values (placeholders included) agree with the key: 24 clean files
    refusal      the oversized file is refused before anything runs
    target       Strata's suggested target equals the documented one: 21 files with a target
    problem      classification / regression / grouping named correctly: 22 files
    recall       share of each key's must-find facts the report mentions: clean files
    detection    planted problems found (recall) and reported problems that are real (precision): 10 copies
    consistency  repeated files give the same target, problem type and must-finds
    cost, time   from the run itself

"The report mentions a fact" means one item of the report (an insight, a finding, a flag, a caution or a loading
note) names the fact's column(s) and uses words of the fact's kind (for a correlation, both columns and words such
as "correlated" or "move together"). It is a fixed, published rule, so anyone gets the same scores; the judge
step measures wording quality separately.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path

from eval import download as dl
from eval import faults as F
from eval import make_keys as mk
from eval.run import RUNS_DIR

# Words that show which kind of fact an item is about
KIND_WORDS = {
    "missing": r"missing|gaps?\b|blank|empty|not recorded|null",
    "placeholder_missing": r"placeholder|stands? (in )?for missing|means missing|marks? missing|'\?'|\"\?\"|"
                           r"-200|\bunknown\b|n/a|'-'",
    "correlation": r"correlat|move together|moves with|tracks?\b|\br ?= ?|strong(ly)? (link|relat)|"
                   r"near[- ]duplicate|redundan|same information|almost (fully )?determin|\beta\b|cram",
    "skew": r"skew|long[- ]tail|right[- ]tail|heavy[- ]tail|outlier|extreme|log",
    "imbalance": r"rare|imbalanc|minority|only \d|\d+(\.\d+)?\s?%",
    "id": r"identifier|\bids?\b|unique|row number|index",
    "leak": r"leak|give[sn]? (the answer )?away|copy|copies|near[- ]duplicate|same as the target|derived|"
            r"\bsum\b|add(s)? up|known (only )?after|almost (fully )?determin",
    "not_predictive": r"label|identifier|not (a )?predict|\bcodes?\b|\bnames?\b",
    "cancellations": r"cancel|return|negative",
    "outlier": r"outlier|extreme|unusual|too (large|high|big)|typo|error|times (larger|higher|bigger)",
    "mixed_units": r"\bunits?\b|\bkg\b|\blbs?\b|pound|kilogram|convert",
    "date_order": r"day[- ]first|dd/mm|day/month|day and month|date",
    "duplicate_rows": r"duplicate|repeated|twice|same row|identical rows",
    "constant_column": r"constant|same value|single value|no variation|only one value|never changes|one value",
}
KIND_WORDS["skewed_target"] = KIND_WORDS["skew"]
KIND_WORDS["near_duplicate"] = KIND_WORDS["correlation"]
TWO_COLUMN_KINDS = {"correlation", "near_duplicate", "leak"}
NO_COLUMN_KINDS = {"duplicate_rows"}


# --- What the report says, as separate items ---


def normalise(text: str) -> str:
    """Lower case, with _ - . ( ) as spaces, so 'native-country' matches 'native country'."""
    return re.sub(r"\s+", " ", re.sub(r"[_\-.()/]", " ", str(text).lower())).strip()


def report_items(report: dict, analysis: dict) -> list[dict]:
    """Every separate statement in a finished report, with whether it is presented as a problem."""
    items = []
    for i in report.get("insights", []):
        items.append({"text": f"{i['headline']} {i['detail']}", "problem": i["category"] == "data_quality"})
    for f in report.get("findings", []):
        items.append({"text": f["text"], "problem": f["category"] == "data_quality"})
    for flag in report.get("plan", {}).get("flags", []):
        items.append({"text": f"{flag['column']}: {flag['detail']}", "problem": True})
    readiness = (report.get("suggestions") or {}).get("readiness") or {}
    for line in readiness.get("reasons", []) + readiness.get("cautions", []):
        items.append({"text": line, "problem": True})
    for note in (analysis.get("loading_notes") or []) + (analysis.get("unit_notes") or []):
        items.append({"text": note if isinstance(note, str) else json.dumps(note), "problem": True})
    return items


def mentions(item_text: str, kind: str, columns: list[str]) -> bool:
    """Does this one statement name the fact's column(s) and use words of its kind?"""
    text = normalise(item_text)
    if not re.search(KIND_WORDS[kind], item_text, flags=re.IGNORECASE):
        return False
    if kind in NO_COLUMN_KINDS or not columns:
        return True
    named = sum(normalise(c) in text for c in columns)
    return named >= (2 if kind in TWO_COLUMN_KINDS and len(columns) >= 2 else 1)


def same_name(strata: str | None, key: str | None) -> bool:
    return strata is not None and key is not None and normalise(strata) == normalise(key)


def found(items: list[dict], kind: str, columns: list[str]) -> bool:
    return any(mentions(i["text"], kind, columns) for i in items)


# --- One upload's scores ---


def reading_score(key: dict, analysis: dict) -> dict:
    """Rows, and each key column's missing count, as Strata read them."""
    payloads = {t["tool_name"]: t["payload"] for t in analysis["tool_results"] if t["success"]}
    rows = payloads.get("dataset_inspector", {}).get("shape", {}).get("rows")
    # Strata trims and lower-cases column names when it reads a file, so names are compared tidied
    strata_missing = {normalise(c["name"]): c["missing"] + c.get("placeholders", 0)
                      for c in payloads.get("missing_value_analyzer", {}).get("columns", [])}
    checked = [m for m in key["missing"]]
    agree = [m["column"] for m in checked if strata_missing.get(normalise(m["column"])) == m["count"]]
    return {
        "rows_key": key["rows"], "rows_strata": rows, "rows_match": rows == key["rows"],
        "missing_columns": len(checked), "missing_match": len(agree),
        "missing_disagree": [m["column"] for m in checked if m["column"] not in agree],
    }


def recall_score(key: dict, items: list[dict]) -> dict:
    results = {m["id"]: found(items, m["kind"], m["columns"]) for m in key["must_find"]}
    return {"total": len(results), "found": sum(results.values()), "items": results}


def is_real(item: dict, key: dict, planted: dict | None) -> bool:
    """A reported problem is real if it matches the planted fault or any fact in the source file's key."""
    facts = [(m["kind"], m["columns"]) for m in key["must_find"]]
    facts += [("missing", [m["column"]]) for m in key["missing"]]
    facts += [("correlation", c["columns"]) for c in key["correlations"]]
    facts += [("skew", [s["column"]]) for s in key["skewed"]]
    facts += [("id", [c]) for c in key["id_columns"]]
    facts += [("imbalance", [key["target"]["column"]])] if key.get("target") else []
    # A whole-file statement ("5 of 9 columns have gaps") names no column: it is real when the file has that kind
    # of fact at all. One that names columns must match a fact about those columns.
    text = normalise(item["text"])
    if not any(normalise(c) in text for c in key.get("column_names", [])):
        facts += [("missing", [])] if key["missing"] else []
        facts += [("correlation", [])] if key["correlations"] else []
    if planted:
        facts.append((planted["kind"], planted["columns"]))
    return any(mentions(item["text"], kind, cols) for kind, cols in facts)


# --- The whole run ---


def load_report(reports_dir: Path, report_id: str) -> tuple[dict, dict]:
    folder = reports_dir / report_id
    return (json.loads((folder / "report.json").read_text(encoding="utf-8")),
            json.loads((folder / "analysis.json").read_text(encoding="utf-8")))


def adopt_late_reports(run: dict, run_dir: Path) -> None:
    """Use reports that finished after the runner stopped waiting (it waits 15 minutes for each).

    The job kept going and saved a full report; its cost and target come from Strata's own metrics log and the
    saved analysis. It is marked finished_late, and its time is left out of the time figures, because a report
    that late was held up by something outside the analysis (for example the computer pausing).
    """
    log = run_dir / "metrics.jsonl"
    finished = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                finished[entry["report_id"]] = entry
    for upload in run["uploads"]:
        entry = finished.get(upload.get("report_id"))
        report = run_dir / "reports" / str(upload.get("report_id")) / "report.json"
        if upload["status"] in ("queued", "running") and entry and entry["status"] == "done" and report.exists():
            plan = json.loads((report.parent / "analysis.json").read_text(encoding="utf-8"))["plan"]
            upload.update(status="done", as_expected=upload["expect"] == "analysed", finished_late=True,
                          cost_usd=entry["llm"]["cost_usd"], suggested_target=plan.get("target_column"),
                          problem_type=plan.get("problem_type"))


def score_run(run_dir: Path, keys_dir: Path = mk.KEYS_DIR, fault_keys_dir: Path = F.FAULT_KEYS_DIR) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    problems = {d["slug"]: d["problem"] for d in dl.load_manifest()}
    adopt_late_reports(run, run_dir)
    reports_dir = run_dir / "reports"
    per_upload, repeats = [], {}

    for upload in run["uploads"]:
        name, group = upload["name"], upload["group"]
        entry = {"name": name, "group": group, "status": upload["status"], "as_expected": upload["as_expected"]}
        if group == "fault":
            fault_key = json.loads((fault_keys_dir / f"{name}.json").read_text(encoding="utf-8"))
            key = json.loads((keys_dir / f"{fault_key['source']}.json").read_text(encoding="utf-8"))
        else:
            fault_key = None
            key = json.loads((keys_dir / f"{name.split('#')[0]}.json").read_text(encoding="utf-8"))

        if upload["status"] == "done":
            report, analysis = load_report(reports_dir, upload["report_id"])
            items = report_items(report, analysis)
            target = key.get("target") or {}
            entry["target_key"] = target.get("column")
            entry["target_strata"] = upload.get("suggested_target")
            entry["problem_key"] = problems[key["slug"]]
            entry["problem_strata"] = upload.get("problem_type")
            if group != "fault":
                entry["reading"] = reading_score(key, analysis)
                entry["recall"] = recall_score(key, items)
            else:
                planted = fault_key["planted"]
                raised = [i for i in items if i["problem"]]
                entry["detection"] = {
                    "planted_kind": planted["kind"],
                    "found": found(items, planted["kind"], planted["columns"]),
                    "reported_problems": len(raised),
                    "real_problems": sum(is_real(i, key, planted) for i in raised),
                    "strata_checks_for_it": planted["strata_checks_for_it"],
                }
            if group in ("clean", "repeat") and name.split("#")[0] in run_repeated(run):
                repeats.setdefault(name.split("#")[0], []).append(entry)
        per_upload.append(entry)

    return {"run": run_dir.name, "mode": run["mode"], "commit": run["commit"],
            "summary": summarise(per_upload, repeats, run), "uploads": per_upload}


def run_repeated(run: dict) -> set[str]:
    return {u["name"].split("#")[0] for u in run["uploads"] if u["group"] == "repeat"}


def share(n: int, d: int) -> dict:
    return {"n": n, "of": d, "pct": round(100 * n / d, 1) if d else None}


def summarise(per_upload: list[dict], repeats: dict, run: dict) -> dict:
    clean = [u for u in per_upload if u["group"] == "clean"]
    done = [u for u in clean if u["status"] == "done"]
    with_target = [u for u in done if u.get("target_key")]
    with_problem = [u for u in done if u.get("problem_key")]
    faults = [u for u in per_upload if u["group"] == "fault"]
    detected = [u for u in faults if u.get("detection", {}).get("found")]
    reported = sum(u.get("detection", {}).get("reported_problems", 0) for u in faults)
    real = sum(u.get("detection", {}).get("real_problems", 0) for u in faults)
    recall_pct = 100 * len(detected) / len(faults) if faults else None
    precision_pct = 100 * real / reported if reported else None
    f1 = (2 * recall_pct * precision_pct / (recall_pct + precision_pct)
          if recall_pct and precision_pct else None)
    must_total = sum(u["recall"]["total"] for u in done)
    must_found = sum(u["recall"]["found"] for u in done)
    refused = [u for u in clean if u["status"] == "refused"]

    consistency = {}
    for slug, entries in repeats.items():
        sets = [{k for k, v in e["recall"]["items"].items() if v} for e in entries if "recall" in e]
        pairs = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in combinations(sets, 2)]
        consistency[slug] = {
            "runs": len(entries),
            "same_target": len({normalise(e.get("target_strata") or "") for e in entries}) == 1,
            "same_problem": len({e.get("problem_strata") for e in entries}) == 1,
            "must_find_overlap": round(statistics.mean(pairs), 3) if pairs else None,
        }

    uploads = run["uploads"]
    done_all = [u for u in uploads if u["status"] == "done"]
    timed = [u for u in done_all if not u.get("finished_late")]
    return {
        "analysed": share(len(done), len(clean) - len(refused)),
        "refusal_as_expected": all(u["as_expected"] for u in refused) if refused else None,  # None: not in this run
        "reading_rows": share(sum(u["reading"]["rows_match"] for u in done), len(done)),
        "reading_missing_columns": share(sum(u["reading"]["missing_match"] for u in done),
                                         sum(u["reading"]["missing_columns"] for u in done)),
        "target": share(sum(same_name(u["target_strata"], u["target_key"]) for u in with_target),
                        len(with_target)),
        "problem_type": share(sum(u["problem_strata"] == u["problem_key"] for u in with_problem), len(with_problem)),
        "must_find_recall": share(must_found, must_total),
        "detection": {
            "recall": share(len(detected), len(faults)),
            "precision": share(real, reported),
            "f1_pct": round(f1, 1) if f1 else None,
            "missed": [u["name"] for u in faults if not u.get("detection", {}).get("found")],
        },
        "consistency": consistency,
        "cost_usd": {"total": round(sum(u.get("cost_usd", 0) for u in uploads), 4),
                     "median_per_report": statistics.median([u.get("cost_usd", 0) for u in done_all]) if done_all else None},
        "seconds": {"median_per_report": statistics.median([u["seconds"] for u in timed]) if timed else None,
                    "max": max((u["seconds"] for u in timed), default=None)},
        "finished_late": [u["name"] for u in uploads if u.get("finished_late")],
    }


# --- Claude's reports, scored with the same rules on the same files ---


def markdown_items(text: str) -> list[dict]:
    """Each paragraph or list line of a Markdown report is one statement, like one Strata insight."""
    items = []
    for block in re.split(r"\n\s*\n", text):
        lines = [line for line in block.splitlines() if line.strip() and not line.startswith("#")]
        if lines and all(re.match(r"\s*(\d+\.|[-*])\s", line) for line in lines):
            items += [{"text": line, "problem": True} for line in lines]
        elif lines:
            items.append({"text": " ".join(lines), "problem": True})
    return items


def target_section(text: str) -> str:
    match = re.search(r"## Target and problem type\s*(.*?)(\n## |\Z)", text, flags=re.DOTALL)
    return match.group(1) if match else ""


PROBLEM_WORDS = {"classification": r"classif", "regression": r"regression", "clustering": r"cluster|grouping"}


def claude_target(section: str, key: dict) -> tuple[bool | None, bool | None]:
    """Did Claude's target section name the documented target, and the right problem type (and no other)?"""
    target = key.get("target")
    named = (re.search(rf"\b{re.escape(normalise(target['column']))}\b", normalise(section)) is not None
             if target else None)
    problem = None
    if key.get("problem"):
        said = {p for p, words in PROBLEM_WORDS.items() if re.search(words, section, flags=re.IGNORECASE)}
        problem = said == {key["problem"]}
    return named, problem


def versus_claude(run_dir: Path, baseline_dir: Path, per_upload: list[dict], keys_dir: Path = mk.KEYS_DIR,
                  fault_keys_dir: Path = F.FAULT_KEYS_DIR) -> dict:
    """Strata and Claude side by side, only on files both finished, with the same matching rules."""
    baseline = json.loads((baseline_dir / "baseline.json").read_text(encoding="utf-8"))
    run = {u["name"]: u for u in json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["uploads"]}
    strata = {u["name"]: u for u in per_upload if u["status"] == "done"}
    problems = {d["slug"]: d["problem"] for d in dl.load_manifest()}
    rows = []
    for result in baseline["results"]:
        name = result["slug"]
        if result["status"] != "done" or name not in strata:
            continue
        text = (baseline_dir / f"{name}.md").read_text(encoding="utf-8")
        items = markdown_items(text)
        row = {"name": name, "group": result.get("group", "fault" if name.startswith("fault-") else "clean"),
               "cost": {"strata": run[name].get("cost_usd"), "claude": result["cost_usd"]},
               "seconds": {"strata": run[name]["seconds"], "claude": result["seconds"]}}
        if row["group"] == "fault":
            planted = json.loads((fault_keys_dir / f"{name}.json").read_text(encoding="utf-8"))["planted"]
            row["detected"] = {"strata": strata[name]["detection"]["found"],
                               "claude": found(items, planted["kind"], planted["columns"])}
        else:
            key = json.loads((keys_dir / f"{name}.json").read_text(encoding="utf-8"))
            key["problem"] = problems[name]
            claude_recall = recall_score(key, items)
            named, problem = claude_target(target_section(text), key)
            row["must_find"] = {"of": claude_recall["total"], "strata": strata[name]["recall"]["found"],
                                "claude": claude_recall["found"]}
            row["target"] = {"strata": same_name(strata[name]["target_strata"], strata[name]["target_key"])
                             if strata[name]["target_key"] else None, "claude": named}
            if problems[name]:  # only datasets whose documentation gives a problem type
                row["problem"] = {"strata": strata[name]["problem_strata"] == problems[name], "claude": problem}
        rows.append(row)

    def total(field, side, rows_=rows):
        return sum(r[field][side] or 0 for r in rows_ if field in r)

    def sides(field, of=None):
        chosen = [r for r in rows if field in r and r[field].get("strata") is not None]
        d = of(chosen) if of else len(chosen)
        return {"strata": share(total(field, "strata", chosen), d), "claude": share(total(field, "claude", chosen), d)}

    return {
        "baseline_run": baseline_dir.name,
        "files": len(rows),
        "must_find_recall": sides("must_find", of=lambda chosen: sum(r["must_find"]["of"] for r in chosen)),
        "target": sides("target"),
        "problem_type": sides("problem"),
        "fault_detection": sides("detected"),
        "cost_usd": {side: round(sum(r["cost"][side] or 0 for r in rows), 4) for side in ("strata", "claude")},
        "median_seconds": {side: statistics.median([r["seconds"][side] for r in rows]) if rows else None
                           for side in ("strata", "claude")},
        "files_detail": rows,
    }


def latest_run() -> Path | None:
    runs = sorted(p for p in RUNS_DIR.glob("*-*") if (p / "run.json").exists())
    return runs[-1] if runs else None


def latest_baseline() -> Path | None:
    runs = sorted(p for p in RUNS_DIR.glob("*-baseline") if (p / "baseline.json").exists())
    return runs[-1] if runs else None


def show(name: str, s: dict) -> str:
    return f"{name:<28} {s['n']}/{s['of']}" + (f"  ({s['pct']}%)" if s["pct"] is not None else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a Strata run (and the Claude baseline) against the answer keys (free).")
    parser.add_argument("--run", type=Path, help="the run folder (default: the latest Strata run)")
    parser.add_argument("--baseline", type=Path, help="the Claude baseline folder (default: the latest)")
    args = parser.parse_args(argv)
    run_dir = args.run or latest_run()
    if not run_dir or not (run_dir / "run.json").exists():
        print("No Strata run found: run python -m eval.run first")
        return 1

    scores = score_run(run_dir)
    baseline_dir = args.baseline or latest_baseline()
    if baseline_dir:
        scores["versus_claude"] = versus_claude(run_dir, baseline_dir, scores["uploads"])
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    s = scores["summary"]
    print(f"Run {scores['run']} ({scores['mode']}, commit {scores['commit']})")
    for name in ("analysed", "reading_rows", "reading_missing_columns", "target", "problem_type", "must_find_recall"):
        print(show(name, s[name]))
    print(f"{'refusal_as_expected':<28} {s['refusal_as_expected']}")
    d = s["detection"]
    print(show("detection recall", d["recall"]), "|", show("precision", d["precision"]).strip(), "| F1", d["f1_pct"])
    if d["missed"]:
        print(f"{'missed faults':<28} {', '.join(d['missed'])}")
    for slug, c in s["consistency"].items():
        print(f"consistency {slug:<16} same target {c['same_target']}, same problem {c['same_problem']}, "
              f"must-find overlap {c['must_find_overlap']}")
    print(f"{'cost':<28} ${s['cost_usd']['total']:.2f} total; median ${s['cost_usd']['median_per_report']} a report")
    print(f"{'time':<28} median {s['seconds']['median_per_report']} s, longest {s['seconds']['max']} s")
    if "versus_claude" in scores:
        v = scores["versus_claude"]
        print(f"\nStrata vs Claude ({v['baseline_run']}, {v['files']} files both finished)")
        for name in ("must_find_recall", "target", "problem_type", "fault_detection"):
            print(f"{name:<28} Strata {show('', v[name]['strata']).strip()}   Claude {show('', v[name]['claude']).strip()}")
        print(f"{'cost':<28} Strata ${v['cost_usd']['strata']:.2f}   Claude ${v['cost_usd']['claude']:.2f}")
        print(f"{'median time':<28} Strata {v['median_seconds']['strata']} s   Claude {v['median_seconds']['claude']} s")
    print(f"\nSaved {run_dir / 'scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
