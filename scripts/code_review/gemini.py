"""Calls Gemini over plain HTTPS and turns its answer into checked findings, with a fallback model and one retry."""
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import httpx2 as httpx
from pydantic import ValidationError

from .models import Finding, GeminiAnswer
from .settings import (API_URL, FALLBACK_MODEL, MAX_OUTPUT_TOKENS, PRIMARY_MODEL, REQUEST_TIMEOUT_SECONDS,
                       RETRY_WAIT_SECONDS)

logger = logging.getLogger(__name__)


class GeminiError(Exception):
    """A call that gave no usable answer. `kind` says why, in words safe to show on a pull request."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


def json_object_text(text: str) -> str:
    """The JSON object in an answer, without any code fence or words around it."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


class GeminiClient:
    """One generateContent request per call. The key goes in a header, never in the URL, so it can't reach logs."""

    def __init__(self, api_key: str, http: Optional[httpx.Client] = None) -> None:
        self._api_key = api_key
        self._http = http or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    def generate(self, model: str, system: str, user: str) -> str:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": MAX_OUTPUT_TOKENS},
        }
        try:
            response = self._http.post(API_URL.format(model=model), json=body,
                                       headers={"x-goog-api-key": self._api_key})
        except httpx.TimeoutException as error:
            raise GeminiError("timed out") from error
        except httpx.HTTPError as error:
            raise GeminiError("network error", type(error).__name__) from error
        if response.status_code != 200:
            raise GeminiError(_status_kind(response.status_code), f"HTTP {response.status_code}")
        try:
            return _answer_text(response.json())
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise GeminiError("unreadable response") from error


def _status_kind(status: int) -> str:
    if status == 429:
        return "rate limit"
    if status in (401, 403):
        return "key rejected"
    if status == 404:
        return "model not available"
    if status >= 500:
        return "Gemini server error"
    return "request refused"


def _answer_text(data: dict) -> str:
    """The answer's text parts, leaving out the model's thinking parts."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no answer")
        raise GeminiError("blocked", str(reason))
    candidate = candidates[0]
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise GeminiError("answer cut off")
    parts = candidate["content"]["parts"]
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))


@dataclass
class BatchOutcome:
    model: Optional[str]  # the model whose answer was used; None when every try failed
    findings: List[Finding] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)  # "gemini-4-hydrogen: rate limit", in order


def review_batch(client: GeminiClient, system: str, user: str,
                 sleep: Callable[[float], None] = time.sleep) -> BatchOutcome:
    """Primary model, then the fallback, then the fallback once more after a pause. Never raises for Gemini's sake.

    A malformed answer counts as a failed try, so the next model gets the same request: one retry, as with every
    other model output in this project. A rejected key stops at once, since every later try would fail the same way.
    """
    tries: Tuple[Tuple[str, float], ...] = ((PRIMARY_MODEL, 0), (FALLBACK_MODEL, 0), (FALLBACK_MODEL, RETRY_WAIT_SECONDS))
    outcome = BatchOutcome(model=None)
    for model, wait in tries:
        if wait:
            sleep(wait)
        try:
            text = client.generate(model, system, user)
            answer = GeminiAnswer.model_validate_json(json_object_text(text))
        except GeminiError as error:
            outcome.failures.append(f"{model}: {error.kind}")
            logger.warning("Gemini try failed (%s): %s", model, error)
            if error.kind == "key rejected":
                break
            continue
        except (ValidationError, json.JSONDecodeError) as error:
            outcome.failures.append(f"{model}: answer not in the required format")
            logger.warning("Gemini answer rejected (%s): %s", model, error)
            continue
        outcome.model, outcome.findings = model, answer.findings
        return outcome
    return outcome
