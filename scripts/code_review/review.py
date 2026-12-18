"""Runs a Gemini code review of the current branch, prints it, saves it as JSON, and can post it on the pull request.

On your machine (reads GEMINI_API_KEY from .env; free tier):
    python -m scripts.code_review.review --base origin/main

In CI (.github/workflows/review.yml) it also posts: --pr <number> --post --out review.json
It never fails because of Gemini: an unavailable review is reported as such and the run still exits 0.
"""
import argparse
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .changes import Batch, ChangedFile, GitError, collect_changes, make_batches, run_git
from .gemini import GeminiClient, review_batch
from .github import GitHubPoster, summary_body
from .models import PlacedFinding, ReviewResult, SkippedFile
from .prompt import SYSTEM_PROMPT, render_batch, render_file
from .settings import MAX_BATCH_CHARS, REVIEW_TIME_BUDGET_SECONDS, RULES_FILES

logger = logging.getLogger("code_review")


def load_rules(root: str, rules_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """The project rules text and where it came from (the first rules file that exists), or (None, None)."""
    candidates = [rules_path] if rules_path else list(RULES_FILES)
    for name in candidates:
        path = Path(root) / name
        if path.is_file():
            return path.read_text(encoding="utf-8"), name
    return None, None


def place(batch: Batch, outcome_findings, model: str) -> List[PlacedFinding]:
    """Check each finding against the batch: a known file, a real line, and whether that line is in the diff."""
    by_path = {changed.path: changed for changed in batch.files}
    placed = []
    for finding in outcome_findings:
        changed: Optional[ChangedFile] = by_path.get(finding.file)
        if changed is not None and finding.line is not None and changed.content is not None:
            if finding.line > max(1, len(changed.content.splitlines())):
                finding = finding.model_copy(update={"line": None})  # a line past the end of the file
        on_line = changed is not None and finding.line is not None and finding.line in changed.commentable
        placed.append(PlacedFinding(finding=finding, model=model, on_diff_line=on_line, known_file=changed is not None))
    return placed


def run_review(base: str, root: str, client: Optional[GeminiClient], rules: Optional[str],
               rules_name: Optional[str], sleep=time.sleep, clock=time.monotonic) -> ReviewResult:
    """Collect, batch, review each batch, and combine. Gemini problems become notes and statuses, never exceptions."""
    commit = run_git(["rev-parse", "HEAD"], root).strip()
    if client is None:
        return ReviewResult(status="skipped", status_reason="no GEMINI_API_KEY available", commit=commit)
    files, skipped = collect_changes(base, root)
    batches, too_large = make_batches(files, MAX_BATCH_CHARS, size_of=lambda changed: len(render_file(changed)))
    skipped += too_large
    result = ReviewResult(status="nothing_to_review", commit=commit, skipped=skipped)
    if not batches:
        return result
    result.notes.append(f"Project rules from `{rules_name}`." if rules_name
                        else "No project rules file was available, so rule breaks were not checked.")

    reviewed, failures = 0, []
    deadline = clock() + REVIEW_TIME_BUDGET_SECONDS
    not_shown = [(item.path, f"in the change, not shown ({item.reason})") for item in skipped]
    for number, batch in enumerate(batches, start=1):
        result.notes.extend(batch.notes)
        in_other_batches = [(changed.path, "in the change, reviewed in another batch")
                            for other in batches if other is not batch for changed in other.files]
        prompt = render_batch(batch, rules, in_other_batches + not_shown)
        outcome = review_batch(client, SYSTEM_PROMPT, prompt, sleep=sleep, clock=clock, deadline=deadline)
        label = f"Batch {number} of {len(batches)}" if len(batches) > 1 else "The review"
        failures += outcome.failures
        if outcome.model is None:
            result.notes.append(f"{label} failed: {describe_failures(outcome.failures)}.")
            result.skipped += [SkippedFile(path=changed.path, reason="review unavailable")
                               for changed in batch.files]
            continue
        reviewed += 1
        if outcome.failures:
            result.notes.append(f"{label} was reviewed by {outcome.model} after: {describe_failures(outcome.failures)}.")
        if outcome.model not in result.models_used:
            result.models_used.append(outcome.model)
        result.findings += place(batch, outcome.findings, outcome.model)

    if reviewed == len(batches):
        result.status = "reviewed"
    elif reviewed:
        result.status = "partial"
    else:
        result.status = "unavailable"
        result.status_reason = _failure_reason(failures)
    return result


def describe_failures(failures: List[str]) -> str:
    """'gemini-3.8-flash: Gemini server error (2 times); gemini-3.6-flash: timed out', in the order they happened."""
    counts = Counter(failures)
    return "; ".join(f"{failure} ({counts[failure]} times)" if counts[failure] > 1 else failure
                     for failure in dict.fromkeys(failures))


def _failure_reason(failures: List[str]) -> str:
    """One short reason for the summary when no batch could be reviewed, the most telling cause first."""
    reasons = (("key rejected", "the API key was rejected"), ("server error", "Gemini's servers were busy (503)"),
               ("rate limit", "the free-tier rate limit was reached"), ("timed out", "Gemini did not answer in time"),
               ("out of time", "the review ran out of time"))
    for marker, reason in reasons:
        if any(marker in failure for failure in failures):
            return reason
    return "Gemini did not answer"


def post(result: ReviewResult, poster: GitHubPoster, commit: str) -> None:
    """Line comments first (new ones only); if GitHub refuses them, the summary carries those findings in full."""
    already = poster.posted_fingerprints()
    new_on_lines = [placed for placed in result.findings
                    if placed.on_diff_line and placed.finding.fingerprint() not in already]
    if not poster.post_line_comments(commit, new_on_lines):
        for placed in new_on_lines:
            placed.on_diff_line = False
        result.notes.append("GitHub refused the line comments, so those findings are listed here in full.")
    poster.upsert_summary(summary_body(result))


def print_report(result: ReviewResult) -> None:
    """The plain-text version for the terminal (this is what Claude shows the user before a push)."""
    print(summary_body(result).replace("<!-- strata-gemini-review -->\n", ""))
    for placed in result.findings:
        finding = placed.finding
        print(f"\n[{finding.severity.upper()}] {finding.file}:{finding.line or '-'}  {finding.title}")
        print(f"  Problem:    {finding.problem}")
        print(f"  Fails when: {finding.failure_case}")
        if finding.suggestion:
            print(f"  Suggestion: {finding.suggestion}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini code review of this branch.")
    parser.add_argument("--base", default="origin/main", help="branch the change will merge into")
    parser.add_argument("--root", default=".", help="repository folder")
    parser.add_argument("--rules", help="project rules file (default: the first of .github/review_rules.md, CLAUDE.md)")
    parser.add_argument("--out", help="save the result as JSON here (the review log)")
    parser.add_argument("--pr", type=int, help="pull request number (with --post)")
    parser.add_argument("--post", action="store_true", help="post the review on the pull request")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:  # local runs keep the key in .env; CI passes it as an environment variable
        from dotenv import load_dotenv
        load_dotenv(Path(args.root) / ".env")
    except ImportError:
        pass
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    rules, rules_name = load_rules(args.root, args.rules)
    try:
        result = run_review(args.base, args.root, GeminiClient(api_key) if api_key else None, rules, rules_name)
    except GitError as error:
        logger.error("%s", error)
        return 2

    if args.post:
        token, repo = os.environ.get("GITHUB_TOKEN", ""), os.environ.get("GITHUB_REPOSITORY", "")
        if not (token and repo and args.pr):
            logger.error("--post needs GITHUB_TOKEN, GITHUB_REPOSITORY and --pr")
            return 2
        post(result, GitHubPoster(token, repo, args.pr), result.commit)
    print_report(result)
    if args.out:
        Path(args.out).write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
