"""Retry Gemini calls that hit a per-minute rate limit.

Architectural boundary: provider resilience only. Chat and embedding wrappers live here so
LangGraph, retrieval, and ingestion keep calling LangChain objects and never see HTTP 429s
that a short wait would clear.

WHY: the Google client retries 429s on a 1s, 2s, 4s schedule and stops inside the same
minute. Free-tier limits are often per minute, and the error tells the caller how long to
wait. This waits for that hint, or for the minute to pass, then tries again.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import TypeVar

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict, Field

logger = logging.getLogger("secure_kb.llm")

# Including the first try. Eight tries cover several minute-windows in one live evaluation.
RATE_LIMIT_ATTEMPTS = 8
# No server hint: wait long enough for a one-minute quota window to move.
_NO_HINT_DELAYS_SECONDS = (20.0, 40.0, 60.0)
_MAX_HINT_DELAY_SECONDS = 90.0
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_STATUS_NAMES = frozenset({"RESOURCE_EXHAUSTED", "UNAVAILABLE"})

_RETRY_IN_RE = re.compile(r"retry in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(
    r"retryDelay['\"]?\s*[:=]\s*['\"]([0-9]+(?:\.[0-9]+)?)s",
    re.IGNORECASE,
)

_T = TypeVar("_T")


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """Return the exception and its cause chain, without looping."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _status_code(exc: BaseException) -> int | None:
    """Return an HTTP-style code from the exception, if it carries one."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _status_name(exc: BaseException) -> str:
    """Return the provider status string, such as `RESOURCE_EXHAUSTED`."""
    status = getattr(exc, "status", None)
    return status if isinstance(status, str) else ""


def _combined_text(exc: BaseException) -> str:
    """Join messages in the cause chain so a wrapped 429 is still visible."""
    return "\n".join(str(item) for item in _exception_chain(exc))


def _header_retry_after(exc: BaseException) -> float | None:
    """Read a numeric `Retry-After` header from any response in the cause chain."""
    for item in _exception_chain(exc):
        response = getattr(item, "response", None)
        headers = getattr(response, "headers", None)
        if headers is None:
            continue
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def retry_after_seconds(exc: BaseException) -> float | None:
    """Return how long the provider asked us to wait, or None when it did not say.

    Args:
        exc: The error raised by a chat or embedding call.

    Returns:
        Delay in seconds from `Retry-After`, `retryDelay`, or "retry in Ns".
    """
    header = _header_retry_after(exc)
    if header is not None:
        return header
    text = _combined_text(exc)
    match = _RETRY_IN_RE.search(text) or _RETRY_DELAY_RE.search(text)
    if match is None:
        return None
    return float(match.group(1))


def is_retryable_rate_limit(exc: BaseException) -> bool:
    """Return whether this error is a transient rate limit or overload.

    A daily quota is not retried: waiting a minute will not raise that cap.

    Args:
        exc: The error raised by a chat or embedding call.

    Returns:
        True when another attempt after a wait can succeed.
    """
    text = _combined_text(exc).lower()
    if "per day" in text or "perday" in text or "daily" in text:
        return False
    for item in _exception_chain(exc):
        code = _status_code(item)
        if code in _RETRYABLE_STATUS_CODES:
            return True
        if _status_name(item).upper() in _RETRYABLE_STATUS_NAMES:
            return True
    upper = _combined_text(exc)
    if "RESOURCE_EXHAUSTED" in upper or "UNAVAILABLE" in upper:
        return True
    lowered = upper.lower()
    return "429" in lowered or "503" in lowered or "too many requests" in lowered


def rate_limit_delay_seconds(exc: BaseException, failed_attempt: int) -> float:
    """Choose the wait before the next attempt.

    Args:
        exc: The rate-limit error from the attempt that just failed.
        failed_attempt: 1-based count of attempts that have failed so far.

    Returns:
        Seconds to sleep. A server hint is used as-is (plus one second). Otherwise the
        wait grows from 20s to 60s so a per-minute window can expire.
    """
    hinted = retry_after_seconds(exc)
    if hinted is not None:
        return min(_MAX_HINT_DELAY_SECONDS, max(1.0, hinted + 1.0))
    index = min(max(failed_attempt, 1) - 1, len(_NO_HINT_DELAYS_SECONDS) - 1)
    return _NO_HINT_DELAYS_SECONDS[index]


def call_with_rate_limit_retry(
    operation: Callable[[], _T],
    *,
    attempts: int = RATE_LIMIT_ATTEMPTS,
    sleep: Callable[[float], None] | None = None,
) -> _T:
    """Run `operation`, waiting and retrying while the provider is rate limiting.

    Args:
        operation: A single chat or embedding call. It takes no arguments.
        attempts: Total tries, including the first. Must be at least 1.
        sleep: Wait function. Defaults to `time.sleep`. Tests pass a fake so they do not really sleep.

    Returns:
        Whatever `operation` returns on the first successful try.

    Raises:
        Exception: The last error when it is not a rate limit, or when every attempt failed.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    # WHY: resolve sleep at call time so tests can replace time.sleep without real waits.
    sleeper = time.sleep if sleep is None else sleep
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt == attempts or not is_retryable_rate_limit(exc):
                raise
            delay = rate_limit_delay_seconds(exc, attempt)
            logger.warning(
                "Gemini rate limit on attempt %s/%s; waiting %.1fs",
                attempt,
                attempts,
                delay,
            )
            sleeper(delay)
    raise RuntimeError("rate-limit retry ended without a result")  # pragma: no cover


class _RetryingRunnable(Runnable):
    """Runnable whose `invoke` waits out a per-minute rate limit.

    WHY: `with_structured_output` returns a Runnable, and that is what the agent calls.
    Retrying here covers the whole structured Gemini call, not only a raw `_generate`.
    """

    def __init__(self, inner: Runnable) -> None:
        self._inner = inner

    def invoke(self, input: object, config: object | None = None, **kwargs: object) -> object:
        """Run the inner runnable, retrying rate-limit errors.

        Args:
            input: Prompt passed to the structured model.
            config: Optional LangChain run config.
            **kwargs: Extra invoke arguments.

        Returns:
            The structured result from the inner runnable.
        """
        return call_with_rate_limit_retry(lambda: self._inner.invoke(input, config, **kwargs))


class RetryingChatModel(BaseChatModel):
    """Chat model that retries `_generate` when Gemini returns a per-minute rate limit.

    Args:
        inner: The provider chat model. Its own short HTTP retry should be turned off
            (`max_retries=1`) so this wait is the one that runs.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseChatModel = Field(exclude=True)

    @property
    def _llm_type(self) -> str:
        """Return the LangChain model type tag."""
        return "rate-limited-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object | None = None,
        **kwargs: object,
    ) -> ChatResult:
        """Generate one reply, retrying rate-limit errors before they reach the caller.

        Args:
            messages: Prompt messages.
            stop: Optional stop sequences.
            run_manager: LangChain callback manager for this run.
            **kwargs: Provider arguments, including structured-output settings.

        Returns:
            The provider's chat result.
        """
        return call_with_rate_limit_retry(
            lambda: self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    def with_structured_output(self, schema: object, *args: object, **kwargs: object) -> Runnable:
        """Delegate to the provider's structured-output mode and retry its invoke.

        WHY: Gemini's JSON-schema mode is implemented on the inner chat model. Using the
        generic method on this wrapper would drop that mode. The agent and MCP search call
        the returned runnable, so the retry has to wrap that invoke.

        Args:
            schema: Output schema (a Pydantic model in this project).
            *args: Positional arguments forwarded to the inner model.
            **kwargs: Keyword arguments forwarded to the inner model.

        Returns:
            A runnable that yields the schema and retries per-minute rate limits.
        """
        runnable = self.inner.with_structured_output(schema, *args, **kwargs)
        return _RetryingRunnable(runnable)


class RetryingEmbeddings(Embeddings):
    """Embeddings that retry `embed_query` and `embed_documents` on a per-minute rate limit.

    Args:
        inner: The provider embeddings object.
    """

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, retrying when the provider is rate limiting.

        Args:
            texts: Document texts.

        Returns:
            One embedding per text.
        """
        return call_with_rate_limit_retry(lambda: self._inner.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        """Embed one query, retrying when the provider is rate limiting.

        Args:
            text: Query text.

        Returns:
            The query embedding.
        """
        return call_with_rate_limit_retry(lambda: self._inner.embed_query(text))
