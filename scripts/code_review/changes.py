"""Collects what changed on the branch (from git), decides what to send, and splits large changes into batches."""
import fnmatch
import logging
import re
import subprocess
from dataclasses import dataclass, field, replace
from typing import FrozenSet, List, Optional, Sequence, Tuple

from .models import SkippedFile
from .settings import SKIP_PATTERNS

logger = logging.getLogger(__name__)

HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class ChangedFile:
    """One changed file: its diff, its full new text (None = diff only), and the new-side lines inside the diff."""

    path: str
    status: str  # A added, M modified, R renamed, D deleted
    patch: str
    content: Optional[str]
    commentable: FrozenSet[int] = frozenset()


@dataclass(frozen=True)
class Batch:
    files: Tuple[ChangedFile, ...]
    notes: Tuple[str, ...] = field(default=())


class GitError(RuntimeError):
    """A git command failed: usually a base branch that was not fetched."""


def run_git(args: Sequence[str], cwd: str) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", check=True)
    except subprocess.CalledProcessError as error:
        raise GitError(f"git {' '.join(args)} failed: {error.stderr.strip()}") from error
    return done.stdout


def is_skipped(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in SKIP_PATTERNS)


def commentable_lines(patch: str) -> FrozenSet[int]:
    """New-file line numbers inside the diff's hunks: the only lines GitHub accepts a line comment on."""
    lines = set()
    for text in patch.splitlines():
        match = HUNK_HEADER.match(text)
        if match:
            start = int(match.group(1))
            count = int(match.group(2)) if match.group(2) is not None else 1
            lines.update(range(start, start + count))
    return frozenset(lines)


def _parse_name_status(output: str) -> List[Tuple[str, str]]:
    """`git diff --name-status` lines -> (status letter, current path). Renames keep their new path."""
    changes = []
    for row in output.splitlines():
        parts = row.split("\t")
        if len(parts) < 2 or not parts[0]:
            continue
        changes.append((parts[0][0], parts[-1]))
    return changes


def collect_changes(base: str, cwd: str) -> Tuple[List[ChangedFile], List[SkippedFile]]:
    """Every file changed between the branch's starting point on `base` and HEAD, split into review / skip."""
    files: List[ChangedFile] = []
    skipped: List[SkippedFile] = []
    for status, path in _parse_name_status(run_git(["diff", "--name-status", "-M", f"{base}...HEAD"], cwd)):
        if is_skipped(path):
            skipped.append(SkippedFile(path=path, reason="generated file or data"))
            continue
        patch = run_git(["diff", "-M", f"{base}...HEAD", "--", path], cwd)
        if "@@" not in patch:
            # Binary files, mode-only changes and pure renames have no text lines to review
            skipped.append(SkippedFile(path=path, reason="no text changes"))
            continue
        content = None if status == "D" else run_git(["show", f"HEAD:{path}"], cwd)
        files.append(ChangedFile(path=path, status=status, patch=patch, content=content,
                                 commentable=frozenset() if status == "D" else commentable_lines(patch)))
    return files, skipped


def make_batches(files: Sequence[ChangedFile], limit: int, size_of) -> Tuple[List[Batch], List[SkippedFile]]:
    """Fill batches in path order (files in one folder tend to belong together) without passing `limit`.

    A file too big on its own is sent as its diff only; a diff too big on its own is not reviewed, and said so,
    rather than cut short: a review that silently ignores part of a change looks complete when it isn't.
    """
    batches: List[Batch] = []
    skipped: List[SkippedFile] = []
    current: List[ChangedFile] = []
    current_notes: List[str] = []
    used = 0
    for changed in sorted(files, key=lambda item: item.path):
        note = None
        if size_of(changed) > limit and changed.content is not None:
            changed = replace(changed, content=None)
            note = f"{changed.path}: the whole file is too large to send, so only its diff was reviewed"
        size = size_of(changed)
        if size > limit:
            skipped.append(SkippedFile(path=changed.path, reason="change too large to review in one request"))
            continue
        if current and used + size > limit:
            batches.append(Batch(files=tuple(current), notes=tuple(current_notes)))
            current, current_notes, used = [], [], 0
        current.append(changed)
        used += size
        if note:
            current_notes.append(note)
    if current:
        batches.append(Batch(files=tuple(current), notes=tuple(current_notes)))
    return batches, skipped
