"""Pydantic models: what Gemini must return, and the review result we print, save and post."""
import hashlib
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .settings import MAX_FINDINGS_PER_BATCH

Severity = Literal["high", "medium", "low"]
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


class Finding(BaseModel):
    """One problem Gemini reports. Unknown extra fields are ignored; missing or malformed ones are rejected."""

    model_config = ConfigDict(extra="ignore")

    file: str = Field(min_length=1, max_length=300)
    line: Optional[int] = Field(default=None, ge=1)
    severity: Severity
    title: str = Field(min_length=1, max_length=200)
    problem: str = Field(min_length=1, max_length=2000)
    failure_case: str = Field(min_length=1, max_length=2000)
    suggestion: str = Field(default="", max_length=2000)

    @field_validator("severity", mode="before")
    @classmethod
    def _lowercase_severity(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("file", mode="before")
    @classmethod
    def _clean_path(cls, value: object) -> object:
        # Models sometimes write "./backend/x.py" or Windows slashes; git paths are plain forward-slash paths
        if isinstance(value, str):
            value = value.strip().replace("\\", "/")
            while value.startswith("./"):
                value = value[2:]
        return value

    def fingerprint(self) -> str:
        """Same file and title = same finding, even if the line moved after a fix elsewhere in the file."""
        key = f"{self.file}|{' '.join(self.title.lower().split())}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


class GeminiAnswer(BaseModel):
    """The whole JSON answer for one batch of files."""

    model_config = ConfigDict(extra="ignore")

    findings: List[Finding] = Field(default_factory=list, max_length=MAX_FINDINGS_PER_BATCH)


class PlacedFinding(BaseModel):
    """A checked finding, with where it can be shown: on its line in the pull request, or only in the summary."""

    finding: Finding
    model: str
    on_diff_line: bool  # GitHub accepts line comments only on lines inside the diff
    known_file: bool  # False when Gemini named a file that was not in its batch


class SkippedFile(BaseModel):
    path: str
    reason: str


ReviewStatus = Literal["reviewed", "partial", "unavailable", "skipped", "nothing_to_review"]


class ReviewResult(BaseModel):
    """Everything one review run produced: saved as JSON (the review log) and rendered for GitHub."""

    status: ReviewStatus
    status_reason: str = ""
    commit: str = ""
    models_used: List[str] = Field(default_factory=list)
    findings: List[PlacedFinding] = Field(default_factory=list)
    skipped: List[SkippedFile] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)

    def counts(self) -> dict:
        totals = {"high": 0, "medium": 0, "low": 0}
        for placed in self.findings:
            totals[placed.finding.severity] += 1
        return totals
