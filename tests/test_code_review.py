"""Tests for the Gemini code reviewer: offline, with a stand-in Gemini and GitHub (httpx MockTransport), free.

Besides example-based checks, the property tests (hypothesis) check rules that must hold for any input, so they do
not rest on expected values the code's author picked: every diff line is commentable, batching never loses or
repeats a file, and no batch passes its limit.
"""
import difflib
import json
import subprocess
from pathlib import Path

import httpx2 as httpx
import pytest
from hypothesis import given, settings as hsettings, strategies as st

from scripts.code_review.changes import ChangedFile, collect_changes, commentable_lines, is_skipped, make_batches
from scripts.code_review.gemini import GeminiClient, GeminiError, json_object_text, review_batch
from scripts.code_review.github import GitHubPoster, summary_body
from scripts.code_review.models import Finding, GeminiAnswer, PlacedFinding, ReviewResult
from scripts.code_review.review import describe_failures, load_rules, place, post, run_review
from scripts.code_review.prompt import SYSTEM_PROMPT, render_batch, render_file
from scripts.code_review.changes import Batch
from scripts.code_review.settings import (FALLBACK_MODEL, PRIMARY_MODEL, RETRY_WAITS_SECONDS,
                                          REVIEW_TIME_BUDGET_SECONDS, SUMMARY_MARKER)


def finding(**overrides) -> dict:
    base = {"file": "backend/utils/deletion.py", "line": 12, "severity": "high", "title": "Chunks outlive the report",
            "problem": "The chunk delete runs after the report row is gone.",
            "failure_case": "Deleting report abc leaves its chunks in the table.", "suggestion": "Delete chunks first."}
    base.update(overrides)
    return base


def gemini_reply(findings, thought: str = "") -> dict:
    parts = ([{"text": thought, "thought": True}] if thought else []) + [{"text": json.dumps({"findings": findings})}]
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}


def client_answering(*responses) -> tuple:
    """A GeminiClient whose requests get the given (status, body) answers in order; also returns the request log."""
    seen = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    return GeminiClient("test-key", http=httpx.Client(transport=httpx.MockTransport(handler))), seen


# --- Checking Gemini's answer -------------------------------------------------------------------------------------

def test_finding_normalises_severity_and_path():
    parsed = Finding.model_validate(finding(severity=" HIGH ", file=".\\backend\\utils\\deletion.py"))
    assert parsed.severity == "high"
    assert parsed.file == "backend/utils/deletion.py"


@pytest.mark.parametrize("broken", [{"severity": "critical"}, {"title": ""}, {"line": 0}, {"failure_case": ""}])
def test_finding_rejects_malformed_fields(broken):
    with pytest.raises(ValueError):
        Finding.model_validate(finding(**broken))


def test_fingerprint_ignores_line_and_spacing():
    one = Finding.model_validate(finding(line=12, title="Chunks  outlive the report"))
    two = Finding.model_validate(finding(line=40, title="chunks outlive the REPORT"))
    assert one.fingerprint() == two.fingerprint()


def test_json_object_text_strips_fences():
    assert json.loads(json_object_text('```json\n{"findings": []}\n```')) == {"findings": []}


# --- Calling Gemini -----------------------------------------------------------------------------------------------

def test_client_sends_key_in_header_not_url_and_skips_thinking():
    client, seen = client_answering((200, gemini_reply([finding()], thought="Let me think...")))
    text = client.generate(PRIMARY_MODEL, "system", "user")
    assert json.loads(text)["findings"][0]["title"] == "Chunks outlive the report"
    assert seen[0].headers["x-goog-api-key"] == "test-key"
    assert "test-key" not in str(seen[0].url)
    assert PRIMARY_MODEL in str(seen[0].url)


@pytest.mark.parametrize("status, kind", [(429, "rate limit"), (403, "key rejected"), (404, "model not available"),
                                          (503, "Gemini server error"), (400, "request refused")])
def test_client_names_http_failures(status, kind):
    client, _ = client_answering((status, {"error": {}}))
    with pytest.raises(GeminiError) as raised:
        client.generate(PRIMARY_MODEL, "s", "u")
    assert raised.value.kind == kind


def test_client_reports_cut_off_and_blocked_answers():
    client, _ = client_answering((200, {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}),
                                 (200, {"promptFeedback": {"blockReason": "SAFETY"}}))
    for kind in ("answer cut off", "blocked"):
        with pytest.raises(GeminiError) as raised:
            client.generate(PRIMARY_MODEL, "s", "u")
        assert raised.value.kind == kind


def test_review_batch_uses_primary_when_it_answers():
    client, seen = client_answering((200, gemini_reply([finding()])))
    outcome = review_batch(client, "s", "u", sleep=lambda _: None)
    assert outcome.model == PRIMARY_MODEL and len(outcome.findings) == 1 and outcome.failures == []
    assert len(seen) == 1


TRIES = len(RETRY_WAITS_SECONDS)  # tries per model


def test_review_batch_retries_a_busy_model_after_a_pause():
    waits = []
    client, seen = client_answering((503, {}), (200, gemini_reply([])))
    outcome = review_batch(client, "s", "u", sleep=waits.append)
    assert outcome.model == PRIMARY_MODEL
    assert outcome.failures == [f"{PRIMARY_MODEL}: Gemini server error"]
    assert waits == [RETRY_WAITS_SECONDS[1]]
    assert len(seen) == 2


def test_review_batch_retries_rate_limits_too():
    client, _ = client_answering((429, {}), (200, gemini_reply([])))
    assert review_batch(client, "s", "u", sleep=lambda _: None).model == PRIMARY_MODEL


def test_review_batch_falls_back_after_every_busy_try():
    waits = []
    client, seen = client_answering(*[(503, {})] * TRIES, (200, gemini_reply([finding()])))
    outcome = review_batch(client, "s", "u", sleep=waits.append)
    assert outcome.model == FALLBACK_MODEL and len(outcome.findings) == 1
    assert outcome.failures == [f"{PRIMARY_MODEL}: Gemini server error"] * TRIES
    assert [PRIMARY_MODEL in str(r.url) for r in seen] == [True] * TRIES + [False]
    assert waits == list(RETRY_WAITS_SECONDS[1:])  # the fallback's first try starts without a pause


def test_review_batch_moves_on_at_once_when_a_model_is_missing():
    client, seen = client_answering((404, {}), (200, gemini_reply([])))
    outcome = review_batch(client, "s", "u", sleep=lambda _: None)
    assert outcome.model == FALLBACK_MODEL and len(seen) == 2
    assert outcome.failures == [f"{PRIMARY_MODEL}: model not available"]


def test_review_batch_starts_no_try_after_the_deadline():
    now = [100.0]
    client, seen = client_answering((503, {}), (503, {}))
    waits = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    # 15 seconds left: the first try runs, the second would have to wait 20 seconds, so it never starts
    outcome = review_batch(client, "s", "u", sleep=sleep, clock=lambda: now[0], deadline=115.0)
    assert outcome.model is None and len(seen) == 1 and waits == []
    assert outcome.failures == [f"{PRIMARY_MODEL}: Gemini server error", f"{PRIMARY_MODEL}: out of time"]


def test_review_batch_treats_malformed_answer_as_a_failed_try():
    client, _ = client_answering((200, gemini_reply([finding(severity="critical")])), (200, gemini_reply([finding()])))
    outcome = review_batch(client, "s", "u", sleep=lambda _: None)
    assert outcome.model == FALLBACK_MODEL
    assert outcome.failures == [f"{PRIMARY_MODEL}: answer not in the required format"]


def test_review_batch_stops_at_once_on_a_rejected_key():
    client, seen = client_answering((401, {}))
    outcome = review_batch(client, "s", "u", sleep=lambda _: None)
    assert outcome.model is None and len(seen) == 1


def test_review_batch_never_raises_when_every_try_fails():
    client, seen = client_answering(*[(503, {})] * (2 * TRIES))
    outcome = review_batch(client, "s", "u", sleep=lambda _: None)
    assert outcome.model is None and len(outcome.failures) == 2 * TRIES and len(seen) == 2 * TRIES


def test_describe_failures_groups_repeats_in_order():
    failures = [f"{PRIMARY_MODEL}: Gemini server error"] * 3 + [f"{FALLBACK_MODEL}: timed out"]
    assert describe_failures(failures) == (f"{PRIMARY_MODEL}: Gemini server error (3 times); "
                                           f"{FALLBACK_MODEL}: timed out")


# --- Diff lines GitHub accepts comments on (property tests) -------------------------------------------------------

lines_strategy = st.lists(st.sampled_from(["a = 1", "b = 2", "return x", "", "# note", "if y:", "pass"]), max_size=40)


@hsettings(max_examples=150, deadline=None)
@given(old=lines_strategy, new=lines_strategy)
def test_every_added_line_is_commentable(old, new):
    patch = "".join(difflib.unified_diff([line + "\n" for line in old], [line + "\n" for line in new],
                                         "a/f.py", "b/f.py", n=3))
    allowed = commentable_lines(patch)
    # Walk the diff independently: every '+' line's new-file number must be allowed, and nothing past the file end
    new_number = 0
    for text in patch.splitlines():
        if text.startswith("@@"):
            new_number = int(text.split("+")[1].split(",")[0].split(" ")[0]) - 1
        elif text.startswith("+") and not text.startswith("+++"):
            new_number += 1
            assert new_number in allowed
        elif text.startswith(" "):
            new_number += 1
    assert all(1 <= line <= len(new) for line in allowed)


def test_commentable_lines_handles_single_line_and_empty_hunks():
    assert commentable_lines("@@ -3 +3 @@\n-x\n+y\n") == frozenset({3})
    assert commentable_lines("@@ -3,2 +2,0 @@\n-x\n-y\n") == frozenset()


# --- Batching (property tests) ------------------------------------------------------------------------------------

files_strategy = st.lists(
    # Small sizes against a small limit, so files that land exactly on the limit (the off-by-one edge) are common
    st.tuples(st.text("abcdefgh/", min_size=1, max_size=12), st.integers(1, 40), st.integers(0, 40)),
    max_size=25, unique_by=lambda item: item[0])


def size_of(changed: ChangedFile) -> int:
    return len(changed.patch) + len(changed.content or "")


@hsettings(max_examples=200, deadline=None)
@given(specs=files_strategy, limit=st.integers(10, 90))
def test_batches_never_lose_repeat_or_overfill(specs, limit):
    files = [ChangedFile(path=path, status="M", patch="p" * patch, content="c" * content)
             for path, patch, content in specs]
    batches, skipped = make_batches(files, limit, size_of)
    placed = [changed.path for batch in batches for changed in batch.files]
    # Every file is either in exactly one batch or reported as not reviewed, never both, never silently dropped
    assert sorted(placed + [item.path for item in skipped]) == sorted(path for path, _, _ in specs)
    assert len(placed) == len(set(placed))
    assert all(sum(size_of(changed) for changed in batch.files) <= limit for batch in batches)
    # A file whose diff alone is over the limit is the only reason to skip one
    assert all(next(p for path, p, _ in specs if path == item.path) > limit for item in skipped)


def test_batch_boundary_is_exact():
    files = [ChangedFile(path=name, status="M", patch="p" * 50, content="") for name in ("a.py", "b.py", "c.py")]
    batches, _ = make_batches(files, 100, size_of)
    assert [len(batch.files) for batch in batches] == [2, 1]  # 50 + 50 fits exactly; the third starts a new batch
    batches, _ = make_batches(files[:2] + [ChangedFile(path="d.py", status="M", patch="p", content="")], 100, size_of)
    assert [len(batch.files) for batch in batches] == [2, 1]  # 101 would pass the limit by one


def test_large_file_is_sent_as_diff_only_with_a_note():
    files = [ChangedFile(path="big.py", status="M", patch="p" * 10, content="c" * 500)]
    batches, skipped = make_batches(files, 100, size_of)
    assert skipped == [] and batches[0].files[0].content is None
    assert "only its diff was reviewed" in batches[0].notes[0]


@pytest.mark.parametrize("path, skip", [("frontend/package-lock.json", True), ("examples/x/report.json", True),
                                        ("tests/sample_data/shop.csv", True), ("img/logo.png", True),
                                        ("backend/utils/deletion.py", False), ("frontend/src/App.tsx", False)])
def test_generated_files_and_data_are_skipped(path, skip):
    assert is_skipped(path) is skip


# --- The prompt ---------------------------------------------------------------------------------------------------

def test_prompt_numbers_lines_and_marks_material_as_data():
    changed = ChangedFile(path="a.py", status="M", patch="@@ -1 +1 @@\n-x\n+y\n", content="y\nz\n",
                          commentable=frozenset({1}))
    text = render_batch(Batch(files=(changed,)), rules="Python calculates. LLM interprets.")
    assert '<file path="a.py" status="M">' in text
    assert "    2| z" in text
    assert "<project_rules>\nPython calculates. LLM interprets.\n</project_rules>" in text
    assert "Not available" in render_batch(Batch(files=(changed,)), rules=None)
    assert "<full_file>" not in render_file(ChangedFile(path="a.py", status="M", patch="@@", content=None))


def test_prompt_lists_files_from_other_batches_as_part_of_the_change():
    changed = ChangedFile(path="a.py", status="M", patch="@@ -1 +1 @@\n-x\n+y\n", content="y\n")
    text = render_batch(Batch(files=(changed,)), rules=None,
                        others=[("b.py", "in the change, reviewed in another batch")])
    overview = text[text.index("<change_overview>"):text.index("</change_overview>")]
    assert "- a.py: shown below" in overview
    assert "- b.py: in the change, reviewed in another batch" in overview


def test_instructions_forbid_missing_file_and_unknown_package_claims():
    assert "never report one of them as missing" in SYSTEM_PROMPT
    assert "Never report a package, library version, model name or API as" in SYSTEM_PROMPT


# --- A real git repository, end to end with stand-in Gemini --------------------------------------------------------

def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "app.py").write_text("def total(rows):\n    return sum(rows)\n", encoding="utf-8")
    (tmp_path / "old.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "switch", "-q", "-c", "feature")
    lines = ["def total(rows):", "    return sum(rows)", "", "def average(rows):", "    return sum(rows) / len(rows)"]
    (tmp_path / "app.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "old.py").unlink()
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "feature")
    return tmp_path


def test_collect_changes_reads_the_branch(repo):
    files, skipped = collect_changes("main", str(repo))
    by_path = {changed.path: changed for changed in files}
    assert set(by_path) == {"app.py", "old.py"}
    assert by_path["app.py"].commentable >= {4, 5} and "average" in by_path["app.py"].content
    assert by_path["old.py"].status == "D" and by_path["old.py"].content is None
    assert [item.path for item in skipped] == ["package-lock.json"]


def test_run_review_places_findings_on_and_off_diff_lines(repo):
    findings = [finding(file="app.py", line=5, title="Empty list divides by zero"),
                finding(file="app.py", line=999, title="Line past the end", severity="low"),
                finding(file="elsewhere.py", line=3, title="Unknown file", severity="medium")]
    client, seen = client_answering((200, gemini_reply(findings)))
    result = run_review("main", str(repo), client, rules="Never divide without a check.", rules_name="rules.md")
    assert result.status == "reviewed" and result.models_used == [PRIMARY_MODEL]
    placed = {item.finding.title: item for item in result.findings}
    assert placed["Empty list divides by zero"].on_diff_line is True
    assert placed["Line past the end"].finding.line is None and placed["Line past the end"].on_diff_line is False
    assert placed["Unknown file"].known_file is False
    sent = json.loads(seen[0].content)["contents"][0]["parts"][0]["text"]
    assert "Never divide without a check." in sent
    # The lock file is named in the overview (so it is never "missing") but its content is never sent
    assert "- package-lock.json: in the change, not shown (generated file or data)" in sent
    assert '<file path="package-lock.json"' not in sent


def test_run_review_tells_each_batch_about_the_others(repo, monkeypatch):
    # A limit that fits each file alone but not both together: two batches
    import scripts.code_review.review as review_module
    files, _ = collect_changes("main", str(repo))
    sizes = sorted(len(render_file(changed)) for changed in files)
    monkeypatch.setattr(review_module, "MAX_BATCH_CHARS", sizes[-1])
    client, seen = client_answering((200, gemini_reply([])), (200, gemini_reply([])))
    result = run_review("main", str(repo), client, None, None, sleep=lambda _: None)
    assert result.status == "reviewed" and len(seen) == 2
    first, second = (json.loads(r.content)["contents"][0]["parts"][0]["text"] for r in seen)
    assert "- old.py: in the change, reviewed in another batch" in first or \
           "- app.py: in the change, reviewed in another batch" in first
    assert "reviewed in another batch" in second


def test_run_review_without_a_key_or_gemini_is_reported_not_raised(repo):
    assert run_review("main", str(repo), None, None, None).status == "skipped"
    client, _ = client_answering(*[(429, {})] * TRIES, *[(503, {})] * TRIES)
    result = run_review("main", str(repo), client, None, None, sleep=lambda _: None)
    assert result.status == "unavailable" and result.status_reason == "Gemini's servers were busy (503)"
    assert f"({TRIES} times)" in " ".join(result.notes)


def test_run_review_stops_starting_batches_when_out_of_time(repo):
    # A clock that is already past the budget after the first look: no request is ever sent
    ticks = iter([0.0] + [REVIEW_TIME_BUDGET_SECONDS + 1.0] * 20)
    client, seen = client_answering()
    result = run_review("main", str(repo), client, None, None, sleep=lambda _: None, clock=lambda: next(ticks))
    assert result.status == "unavailable" and result.status_reason == "the review ran out of time"
    assert seen == []
    assert {item.path for item in result.skipped} >= {"app.py", "old.py"}


def test_load_rules_prefers_the_review_rules_file(tmp_path):
    (tmp_path / "CLAUDE.md").write_text("private rules", encoding="utf-8")
    assert load_rules(str(tmp_path), None) == ("private rules", "CLAUDE.md")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "review_rules.md").write_text("public rules", encoding="utf-8")
    assert load_rules(str(tmp_path), None) == ("public rules", ".github/review_rules.md")
    assert load_rules(str(tmp_path / "missing"), None) == (None, None)


# --- Posting on the pull request ----------------------------------------------------------------------------------

class FakeGitHub:
    """Just enough of GitHub's API: issue comments, review comments, and creating a review."""

    def __init__(self, refuse_review: bool = False):
        self.issue_comments, self.review_comments, self.reviews = [], [], []
        self.refuse_review = refuse_review

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if method == "GET" and path.endswith("/issues/7/comments"):
            return httpx.Response(200, json=self.issue_comments)
        if method == "GET" and path.endswith("/pulls/7/comments"):
            return httpx.Response(200, json=self.review_comments)
        if method == "POST" and path.endswith("/issues/7/comments"):
            self.issue_comments.append({"id": len(self.issue_comments) + 1, **json.loads(request.content)})
            return httpx.Response(201, json={})
        if method == "PATCH" and "/issues/comments/" in path:
            comment_id = int(path.rsplit("/", 1)[1])
            next(c for c in self.issue_comments if c["id"] == comment_id).update(json.loads(request.content))
            return httpx.Response(200, json={})
        if method == "POST" and path.endswith("/pulls/7/reviews"):
            if self.refuse_review:
                return httpx.Response(422, json={"message": "line must be part of the diff"})
            body = json.loads(request.content)
            self.reviews.append(body)
            self.review_comments += [{"body": c["body"]} for c in body["comments"]]
            return httpx.Response(200, json={})
        return httpx.Response(404, json={})


def make_result() -> ReviewResult:
    on_line = PlacedFinding(finding=Finding.model_validate(finding()), model=PRIMARY_MODEL, on_diff_line=True,
                            known_file=True)
    off_line = PlacedFinding(finding=Finding.model_validate(finding(title="Missing lock", severity="low", line=None)),
                             model=PRIMARY_MODEL, on_diff_line=False, known_file=True)
    return ReviewResult(status="reviewed", commit="abc123", models_used=[PRIMARY_MODEL], findings=[on_line, off_line])


def poster_for(fake: FakeGitHub) -> GitHubPoster:
    return GitHubPoster("token", "owner/strata", 7, http=httpx.Client(transport=httpx.MockTransport(fake)))


def test_second_push_updates_the_summary_and_does_not_repeat_line_comments():
    fake = FakeGitHub()
    post(make_result(), poster_for(fake), "abc123")
    post(make_result(), poster_for(fake), "def456")
    assert len(fake.issue_comments) == 1 and SUMMARY_MARKER in fake.issue_comments[0]["body"]
    assert len(fake.reviews) == 1 and len(fake.reviews[0]["comments"]) == 1
    assert fake.reviews[0]["comments"][0]["line"] == 12


def test_refused_line_comments_move_into_the_summary():
    fake = FakeGitHub(refuse_review=True)
    post(make_result(), poster_for(fake), "abc123")
    body = fake.issue_comments[0]["body"]
    assert "Chunks outlive the report" in body and "**Fails when:**" in body
    assert "GitHub refused the line comments" in body


def test_summary_states_unavailable_reviews_plainly():
    body = summary_body(ReviewResult(status="unavailable", status_reason="rate limit", commit="abc"))
    assert "Review unavailable: rate limit. This change was not reviewed." in body
    body = summary_body(make_result())
    assert f"Reviewed by {PRIMARY_MODEL}. 2 findings: 1 high, 1 low." in body
    assert body.index("[high]") < body.index("[low]")
