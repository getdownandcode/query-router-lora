"""Shared prompt, parsing, confidence, auth, and rate-limit helpers.

Pure Python stdlib module (zero heavy dependencies) so ``serve.py``, tests,
and training notebooks can import a single source of truth without pulling in
``torch``, ``transformers``, ``modal``, or ``fastapi``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import hmac
import math
import re
import threading
import time

BASE_MODEL = "Qwen/Qwen3-0.6B"
ADAPTER_V1 = "AmarKP/query-router-lora"  # Live adapter — do not overwrite.
ADAPTER_V2 = "AmarKP/query-router-lora-v2"  # Target repo for newly trained adapters.

LABELS = ["documents", "sql", "both", "refuse"]

SYSTEM = (
    "Route the question. Reply with one word: documents (report text), "
    "sql (numbers from tables), both (numbers and explanation), or "
    "refuse (prediction, advice, off-topic, or an action)."
)

# Verified against Qwen/Qwen3-0.6B tokenizer.json (add_special_tokens=False):
#   "documents" -> [50778] ('documents')
#   "sql"       -> [3544]  ('sql')
#   "both"      -> [21028] ('both')
#   "refuse"    -> [1097, 810] ('ref', 'use') -- 2 tokens! First token 1097 is shared
#                  with "refusal"/"refused", so always verify full decoded text via parse_label().
LABEL_FIRST_TOKEN_IDS: dict[str, int] = {
    "documents": 50778,
    "sql": 3544,
    "both": 21028,
    "refuse": 1097,
}

MAX_QUESTION_CHARS = 500

_FIRST_WORD_RE = re.compile(r"^([a-z]+)(?:$|[\s.,!?;:)\]'\"])")
_ANSWERABLE_SINGLE_SOURCE_LABELS = frozenset({"documents", "sql"})
_PRUNE_KEY_THRESHOLD = 256


def build_messages(question: str) -> list[dict[str, str]]:
    """Build chat messages using the shared system prompt and truncated question."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question.strip()[:MAX_QUESTION_CHARS]},
    ]


def validate_question(body: object) -> tuple[str | None, str | None]:
    """Validate an incoming request payload and return ``(question, error)``.

    Rejects non-dict bodies, missing or non-string ``"question"`` fields, and
    blank/whitespace-only values so callers fail fast with clear 4xx errors.
    """
    if not isinstance(body, dict):
        return None, "Request body must be a JSON object"
    if "question" not in body:
        return None, "Missing required field: 'question'"
    raw = body["question"]
    if not isinstance(raw, str):
        return None, "Field 'question' must be a string"
    cleaned = raw.strip()
    if not cleaned:
        return None, "Field 'question' must not be empty"
    return cleaned[:MAX_QUESTION_CHARS], None


def parse_label(raw_text: str) -> str:
    """Strictly parse the model's first word into a known route or ``"invalid"``.

    Avoids naive ``startswith`` checks that would silently accept words like
    ``"refusal"``, ``"refund"``, ``"bothy"``, ``"sqlize"``, or ``"documents123"``,
    and never masks unexpected output by defaulting to ``"refuse"``.
    """
    if not isinstance(raw_text, str):
        return "invalid"
    text = raw_text.strip().lower()
    match = _FIRST_WORD_RE.match(text)
    if not match:
        return "invalid"
    word = match.group(1)
    return word if word in LABELS else "invalid"


def label_probs_from_logits(
    logits: Sequence[float],
    token_ids: dict[str, int] = LABEL_FIRST_TOKEN_IDS,
) -> dict[str, float]:
    """Compute numerically stable softmax probabilities over label first tokens.

    Raises ``ValueError`` if ``token_ids`` is empty or any token ID falls
    outside ``[0, len(logits))``.
    """
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    n = len(logits)
    selected: dict[str, float] = {}
    for label, token_id in token_ids.items():
        if token_id < 0 or token_id >= n:
            raise ValueError(
                f"Token ID {token_id} for label {label!r} is out of range for logits of length {n}"
            )
        selected[label] = float(logits[token_id])

    max_logit = max(selected.values())
    exps = {label: math.exp(val - max_logit) for label, val in selected.items()}
    total = sum(exps.values())
    return {label: val / total for label, val in exps.items()}


def confidence_for_route(route: str, probs: dict[str, float]) -> float | None:
    """Return the calibrated probability for a valid route, or ``None`` if invalid."""
    if route == "invalid" or route not in LABELS:
        return None
    return probs.get(route)


def apply_confidence_threshold(
    route: str,
    confidence: float | None,
    threshold: float | None,
) -> tuple[str, bool]:
    """Escalate low-confidence single-source routes to ``"both"``.

    Only ``"documents"`` and ``"sql"`` fall back so uncertain retrieval queries
    still answer safely without overriding ``"refuse"``, ``"both"``, or ``"invalid"``.
    """
    if threshold is None or confidence is None:
        return route, False
    if route in _ANSWERABLE_SINGLE_SOURCE_LABELS and confidence < threshold:
        return "both", True
    return route, False


def check_api_key(
    expected_key: str | None,
    x_api_key: str | None,
    authorization: str | None,
) -> tuple[bool, int, str]:
    """Verify an API key from ``X-API-Key`` or ``Authorization: Bearer <token>``.

    Fails closed (500) when the server secret is unset and compares tokens in
    constant time as UTF-8 bytes to avoid timing leaks and non-ASCII crashes.
    """
    if not expected_key:
        return False, 500, "Server auth secret is not configured"

    provided: str | None = None
    if x_api_key is not None and x_api_key.strip():
        provided = x_api_key.strip()
    elif authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            provided = parts[1].strip()

    if not provided:
        return False, 401, "Missing API key"

    if hmac.compare_digest(provided.encode("utf-8"), expected_key.encode("utf-8")):
        return True, 200, ""
    return False, 401, "Invalid API key"


class SlidingWindowLimiter:
    """Thread-safe per-key sliding-window rate limiter.

    Tracks monotonic request timestamps per key and periodically prunes empty
    buckets once the key table grows past 256 entries so memory stays bounded.
    """

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)`` for the given key."""
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds

        with self._lock:
            if len(self._buckets) > _PRUNE_KEY_THRESHOLD:
                for existing_key in list(self._buckets):
                    q = self._buckets[existing_key]
                    while q and q[0] <= cutoff:
                        q.popleft()
                    if not q:
                        del self._buckets[existing_key]

            bucket = self._buckets.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    del self._buckets[key]
                    bucket = None

            if bucket is not None and len(bucket) >= self.max_requests:
                retry_after = max(0.0, self.window_seconds - (current - bucket[0]))
                return False, retry_after

            if self.max_requests <= 0:
                return False, max(0.0, self.window_seconds)

            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            bucket.append(current)
            return True, 0.0
