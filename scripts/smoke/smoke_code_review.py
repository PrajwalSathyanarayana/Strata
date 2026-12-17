"""Smoke test for the Gemini code reviewer (a throwaway git repository, stand-in Gemini and GitHub; offline, free).

The example: a branch adds `average(rows)`, which divides by len(rows), deletes old.py and updates
package-lock.json. Gemini is rate-limited on the first model, then the fallback answers with two findings: one on
the new division line (shown on that line) and one with no line (shown in the summary only). A second push must
update the summary in place and not repeat the line comment.

Run from the project root:
    python -m scripts.smoke.smoke_code_review
"""
import json
import subprocess
import tempfile
from pathlib import Path

import httpx2 as httpx

from scripts.code_review.gemini import GeminiClient
from scripts.code_review.github import GitHubPoster
from scripts.code_review.review import post, run_review
from scripts.code_review.settings import FALLBACK_MODEL, SUMMARY_MARKER
from scripts.smoke.common import SmokeRunner
from tests.test_code_review import FakeGitHub, finding, gemini_reply


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)


def make_repo(root: Path) -> None:
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "smoke@example.com")
    git(root, "config", "user.name", "Smoke")
    (root / "app.py").write_text("def total(rows):\n    return sum(rows)\n", encoding="utf-8")
    (root / "old.py").write_text("x = 1\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "base")
    git(root, "switch", "-q", "-c", "feature")
    (root / "app.py").write_text("def total(rows):\n    return sum(rows)\n\n\ndef average(rows):\n"
                                 "    return sum(rows) / len(rows)\n", encoding="utf-8")
    (root / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (root / "old.py").unlink()
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "feature")


def main() -> None:
    runner = SmokeRunner("Gemini code reviewer")
    root = Path(tempfile.mkdtemp())
    make_repo(root)

    answers = [(429, {}), (200, gemini_reply([
        finding(file="app.py", line=6, title="average() divides by zero on an empty list"),
        finding(file="app.py", line=None, severity="low", title="No test covers average()")]))]
    sent = []

    def gemini(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body = answers.pop(0)
        return httpx.Response(status, json=body)

    client = GeminiClient("smoke-key", http=httpx.Client(transport=httpx.MockTransport(gemini)))
    result = run_review("main", str(root), client, rules="Never divide without checking for zero.",
                        rules_name="review_rules.md", sleep=lambda _: None)

    runner.section("Review of the branch")
    runner.check("status", "reviewed", result.status)
    runner.check("model that answered (after the first was rate-limited)", [FALLBACK_MODEL], result.models_used)
    runner.check("Gemini requests sent", 2, len(sent))
    runner.check("generated file not sent", ["package-lock.json"], [item.path for item in result.skipped])
    prompt = json.loads(sent[-1].content)["contents"][0]["parts"][0]["text"]
    runner.check("project rules included in the prompt", True, "Never divide without checking for zero." in prompt)
    placed = {item.finding.title: item.on_diff_line for item in result.findings}
    runner.check("division finding shown on its line", True, placed["average() divides by zero on an empty list"])
    runner.check("finding without a line kept for the summary", False, placed["No test covers average()"])

    runner.section("Posting, then a second push")
    fake = FakeGitHub()
    poster = GitHubPoster("token", "owner/strata", 7, http=httpx.Client(transport=httpx.MockTransport(fake)))
    post(result, poster, result.commit)
    post(result, poster, result.commit)
    runner.check("summary comments on the pull request", 1, len(fake.issue_comments))
    runner.check("summary carries the marker", True, SUMMARY_MARKER in fake.issue_comments[0]["body"])
    runner.check("line comments posted (not repeated on the second push)", 1,
                 sum(len(review["comments"]) for review in fake.reviews))
    runner.check("summary counts", True, "2 findings: 1 high, 1 low." in fake.issue_comments[0]["body"])
    runner.finish()


if __name__ == "__main__":
    main()
