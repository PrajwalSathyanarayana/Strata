"""The comparison baseline: Claude Opus with its code-execution tool, given the same file as Strata.

Run from the project root (after `python -m eval.download`):
    python -m eval.baseline --show-prompt              free: print exactly what Claude will be sent
    python -m eval.baseline --live --confirm           real calls on 22 files (12 datasets + 10 fault copies): COSTS MONEY
    python -m eval.baseline --live --confirm --only titanic
    python -m eval.baseline --live --confirm --repeats   2 more runs of Strata's 5 repeated datasets: consistency

"Claude as a data analyst with Python": the file is placed in Claude's sandbox, where it can run pandas and
scikit-learn, and Claude is asked for the same parts Strata's report has (what is worth knowing, the target and
problem type, hypotheses, models). Like Strata it starts blind: no target given, and nothing about the answer keys
or any planted problem. It also gets the 10 fault copies, so problem detection is measured on both sides with the
same rules. Same model, effort and server-side fallback as Strata's analysis calls. Results go to
eval/runs/<when>-baseline/ (not committed): one <slug>.md report each, and baseline.json with time, tokens and cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from eval import download as dl
from eval import run as R

EVAL_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVAL_DIR / "runs"

MODEL = "claude-opus-5-5"  # Strata's analysis model
EFFORT = "medium"  # Strata's analysis effort
MAX_TOKENS = 64000  # thinking + code + the report; streamed, so no request timeout
MAX_CONTINUES = 10  # the sandbox pauses long turns; resume at most this many times
CODE_TOOL = {"type": "code_execution_20260521", "name": "code_execution"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
HYPOTHESES = 3  # Strata's defaults
MODELS = 3

SYSTEM_PROMPT = f"""You are an experienced data analyst. You have a Python sandbox with pandas, numpy, scipy and
scikit-learn, and the user's data file is in it.

Analyse the file the way you would for a colleague who will decide what to do next with this data. Run code to
check everything you say: every number in your report must come from your own calculations on this file.

Write the final report in Markdown with exactly these sections:

## Target and problem type
The column you would predict (or say there is no clear target and what kind of analysis fits instead), and whether
that makes it classification, regression or grouping (clustering). One or two sentences on why.

## What is worth knowing
The most important findings, most important first: data quality problems, strong relationships, unusual values,
patterns over time. Each one a short bold headline followed by one to three sentences with the numbers behind it
and why it matters.

## Hypotheses to test
Exactly {HYPOTHESES}, each with how to check it.

## Models to try
Exactly {MODELS} scikit-learn models (or clustering methods if there is no target), each with the scikit-learn class
name and why it suits this data.

Write for a reader who knows some statistics but is busy: plain words, no code in the report."""

USER_PROMPT = "Here is my data file, {name}. Please analyse it and write the report."


def comparison_datasets() -> list[dict]:
    return [d for d in dl.load_manifest() if d["comparison"]]


def repeat_uploads() -> list:
    """The same extra runs Strata had: 2 more of each repeated dataset (titanic#2, titanic#3, ...)."""
    return [u for u in R.uploads() if u.group == "repeat"]


def baseline_uploads(only: set[str] | None = None) -> list:
    """The 12 comparison datasets and the 10 fault copies: the same files, by the same paths, as the Strata run."""
    compared = {d["slug"] for d in comparison_datasets()}
    items = [u for u in R.uploads() if (u.group == "clean" and u.name in compared) or u.group == "fault"]
    return [u for u in items if not only or u.name in only]


def price_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    from backend.config import MODEL_PRICES_PER_MILLION  # Strata's own price table, so both sides cost the same

    per_in, per_out = MODEL_PRICES_PER_MILLION[model]
    return round((input_tokens * per_in + output_tokens * per_out) / 1_000_000, 4)


def report_text(content) -> str:
    """The text blocks of Claude's last message, joined (thinking and code blocks are not the report)."""
    return "\n\n".join(block.text for block in content if block.type == "text").strip()


def code_calls(content) -> int:
    """How many times Claude ran code in this response (usage has no counter for it, so count the calls)."""
    return sum(block.type == "server_tool_use" for block in content)


def analyse(client, path: Path) -> dict:
    """Upload one file, let Claude analyse it with code execution, and return the report with its costs."""
    start = time.perf_counter()
    uploaded = client.files.upload(file=path)
    messages = [{"role": "user", "content": [
        {"type": "text", "text": USER_PROMPT.format(name=path.name)},
        {"type": "container_upload", "file_id": uploaded.id},
    ]}]
    totals = {"input_tokens": 0, "output_tokens": 0, "code_runs": 0, "cost_usd": 0.0, "requests": 0}
    container = None
    try:
        for _ in range(MAX_CONTINUES + 1):
            request = dict(model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT, messages=messages,
                           tools=[CODE_TOOL], output_config={"effort": EFFORT},
                           betas=[FALLBACK_BETA], fallbacks="default")
            if container:
                request["container"] = container
            with client.beta.messages.stream(**request) as stream:
                response = stream.get_final_message()

            usage = response.usage
            input_tokens = (usage.input_tokens + (usage.cache_creation_input_tokens or 0)
                            + (usage.cache_read_input_tokens or 0))
            totals["requests"] += 1
            totals["input_tokens"] += input_tokens
            totals["output_tokens"] += usage.output_tokens
            totals["code_runs"] += code_calls(response.content)
            totals["cost_usd"] += price_usd(response.model, input_tokens, usage.output_tokens)
            container = getattr(getattr(response, "container", None), "id", None) or container

            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue
            break
    finally:
        client.files.delete(uploaded.id)  # nothing of the user's file left on the API side

    totals["cost_usd"] = round(totals["cost_usd"], 4)
    text = report_text(response.content)
    return {
        "status": "done" if response.stop_reason == "end_turn" and text else response.stop_reason,
        "model": response.model,  # differs from MODEL only if a fallback answered
        "seconds": round(time.perf_counter() - start, 1),
        "report": text,
        **totals,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Claude-with-code-execution baseline.")
    parser.add_argument("--show-prompt", action="store_true", help="print the prompts and the files; free")
    parser.add_argument("--live", action="store_true", help="real Claude calls (needs --confirm): costs money")
    parser.add_argument("--confirm", action="store_true", help="confirms a --live run may spend money")
    parser.add_argument("--only", nargs="+", help="only these names (comparison slugs or fault names)")
    parser.add_argument("--repeats", action="store_true", help="the consistency runs instead (10 files)")
    args = parser.parse_args(argv)

    datasets = repeat_uploads() if args.repeats else baseline_uploads(set(args.only) if args.only else None)
    if not datasets:
        print("Nothing to run: --only names no comparison dataset or fault copy")
        return 1
    if args.show_prompt or not args.live:
        print(f"SYSTEM PROMPT\n{SYSTEM_PROMPT}\n\nUSER MESSAGE\n{USER_PROMPT.format(name='<file name>')}\n")
        print(f"Model {MODEL}, effort {EFFORT}, tool {CODE_TOOL['type']}; datasets: "
              + ", ".join(d.name for d in datasets))
        return 0 if args.show_prompt else 1
    if not args.confirm:
        print(f"A live baseline makes real Claude calls on {len(datasets)} files (roughly $0.15-0.40 each). "
              "Add --confirm to run it.")
        return 1

    missing = [d.path.name for d in datasets if not d.path.exists()]
    if missing:  # checked before any call, so nothing is spent on a half run
        print("Missing data files: " + ", ".join(missing) + ". Run python -m eval.download and python -m eval.faults")
        return 1

    import anthropic

    import backend.config  # noqa: F401  loads the API key from .env, as Strata does

    client = anthropic.Anthropic()
    run_dir = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-baseline{'-repeats' if args.repeats else ''}"
    run_dir.mkdir(parents=True)
    run = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": MODEL, "effort": EFFORT,
           "tool": CODE_TOOL["type"], "system_prompt": SYSTEM_PROMPT, "results": []}
    for d in datasets:
        path = d.path
        try:
            result = analyse(client, path)
        except anthropic.APIError as error:  # one failed dataset never stops the others
            result = {"status": "failed", "error": str(error)[:300], "cost_usd": 0.0}
        (run_dir / f"{d.name}.md").write_text(result.pop("report", ""), encoding="utf-8")
        run["results"].append({"slug": d.name, "group": d.group, "file": path.name, **result})
        (run_dir / "baseline.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verdict = "PASS" if result["status"] == "done" else "FAIL"
        print(f"{verdict}  {d.name:<30} {result['status']:<10} {result.get('seconds', 0):>6} s  "
              f"${result['cost_usd']:.3f}  {result.get('code_runs', 0)} code runs")

    total = round(sum(r["cost_usd"] for r in run["results"]), 4)
    run["total_cost_usd"] = total
    (run_dir / "baseline.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    done = sum(r["status"] == "done" for r in run["results"])
    print(f"\n{done} of {len(run['results'])} baseline reports written; cost ${total:.2f}")
    return 0 if done == len(run["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())
