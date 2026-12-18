"""Shows a review on the pull request: comments on changed lines, plus one summary comment updated in place."""
import logging
from typing import Iterator, List, Optional, Set

import httpx2 as httpx

from .models import SEVERITY_ORDER, PlacedFinding, ReviewResult
from .settings import FINDING_MARKER, SUMMARY_MARKER

logger = logging.getLogger(__name__)

API = "https://api.github.com"
PAGE_SIZE = 100


def finding_body(placed: PlacedFinding) -> str:
    """The full text of one finding, as a line comment."""
    finding = placed.finding
    lines = [FINDING_MARKER.format(fingerprint=finding.fingerprint()),
             f"**[{finding.severity}] {finding.title}**", "", finding.problem, "",
             f"**Fails when:** {finding.failure_case}"]
    if finding.suggestion:
        lines += ["", f"**Suggestion:** {finding.suggestion}"]
    lines += ["", f"_Gemini review ({placed.model}). Advisory only._"]
    return "\n".join(lines)


def _where(placed: PlacedFinding) -> str:
    finding = placed.finding
    place = f"`{finding.file}:{finding.line}`" if finding.line else f"`{finding.file}`"
    if not placed.known_file:
        return f"{place} (a file outside this review's batch)"
    return f"{place} (see the comment on the line)" if placed.on_diff_line else place


def summary_body(result: ReviewResult) -> str:
    """One comment with the status, counts, every finding, and anything that was not reviewed."""
    counts = result.counts()
    total = sum(counts.values())
    lines = [SUMMARY_MARKER, "## Gemini review", ""]
    if result.status in ("reviewed", "partial"):
        models = ", ".join(result.models_used)
        breakdown = ", ".join(f"{counts[level]} {level}" for level in ("high", "medium", "low") if counts[level])
        status = "Reviewed" if result.status == "reviewed" else "Partly reviewed"
        lines.append(f"**Status:** {status} by {models}. "
                     f"{total} finding{'s' if total != 1 else ''}{': ' + breakdown if breakdown else ''}.")
    elif result.status == "nothing_to_review":
        lines.append("**Status:** Nothing to review: no changed source files.")
    else:
        lines.append(f"**Status:** Review unavailable: {result.status_reason}. This change was not reviewed.")
    if result.commit:
        lines.append(f"Commit: `{result.commit[:12]}`")

    if result.findings:
        lines += ["", "### Findings"]
        ordered = sorted(result.findings, key=lambda placed: SEVERITY_ORDER[placed.finding.severity])
        for number, placed in enumerate(ordered, start=1):
            finding = placed.finding
            lines.append(f"{number}. **[{finding.severity}] {finding.title}** - {_where(placed)}")
            if not placed.on_diff_line:
                # Not shown on a line, so the summary carries the whole finding
                lines.append(f"   {finding.problem} **Fails when:** {finding.failure_case}"
                             + (f" **Suggestion:** {finding.suggestion}" if finding.suggestion else ""))
    if result.skipped:
        lines += ["", "### Not reviewed"]
        lines += [f"- `{item.path}`: {item.reason}" for item in result.skipped]
    if result.notes:
        lines += ["", "### Notes"]
        lines += [f"- {note}" for note in result.notes]
    lines += ["", "_A second opinion from another model family. Advisory only: it never blocks a merge._"]
    return "\n".join(lines)


class GitHubPoster:
    """The few GitHub API calls the review needs, with the workflow's own token."""

    def __init__(self, token: str, repo: str, pr: int, http: Optional[httpx.Client] = None) -> None:
        self._repo, self._pr = repo, pr
        self._http = http or httpx.Client(timeout=30)
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                         "X-GitHub-Api-Version": "2022-11-28"}

    def _pages(self, path: str) -> Iterator[dict]:
        page = 1
        while True:
            response = self._http.get(f"{API}{path}", headers=self._headers,
                                      params={"per_page": PAGE_SIZE, "page": page})
            response.raise_for_status()
            items = response.json()
            yield from items
            if len(items) < PAGE_SIZE:
                return
            page += 1

    def upsert_summary(self, body: str) -> None:
        """Edit our earlier summary comment if there is one, otherwise post it."""
        for comment in self._pages(f"/repos/{self._repo}/issues/{self._pr}/comments"):
            if SUMMARY_MARKER in (comment.get("body") or ""):
                response = self._http.patch(f"{API}/repos/{self._repo}/issues/comments/{comment['id']}",
                                            headers=self._headers, json={"body": body})
                response.raise_for_status()
                return
        response = self._http.post(f"{API}/repos/{self._repo}/issues/{self._pr}/comments",
                                   headers=self._headers, json={"body": body})
        response.raise_for_status()

    def posted_fingerprints(self) -> Set[str]:
        """Findings already commented on in an earlier run, so a new push doesn't repeat them."""
        found = set()
        for comment in self._pages(f"/repos/{self._repo}/pulls/{self._pr}/comments"):
            body = comment.get("body") or ""
            start = body.find("<!-- strata-finding:")
            if start != -1:
                found.add(body[start + len("<!-- strata-finding:"):].split(" ", 1)[0].split("-->", 1)[0])
        return found

    def post_line_comments(self, commit: str, findings: List[PlacedFinding]) -> bool:
        """One review holding all new line comments. False when GitHub refuses it (e.g. a line outside the diff)."""
        if not findings:
            return True
        comments = [{"path": placed.finding.file, "line": placed.finding.line, "side": "RIGHT",
                     "body": finding_body(placed)} for placed in findings]
        response = self._http.post(f"{API}/repos/{self._repo}/pulls/{self._pr}/reviews", headers=self._headers,
                                   json={"commit_id": commit, "event": "COMMENT", "comments": comments})
        if response.status_code == 422:
            logger.warning("GitHub refused the line comments: %s", response.text[:300])
            return False
        response.raise_for_status()
        return True
