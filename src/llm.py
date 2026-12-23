"""Unified Groq LLM client with accurate unthrottled latency measurement."""

from __future__ import annotations

from collections import deque
import re
import time
from dataclasses import dataclass, field
from typing import Any

from src.config import get_api_key


class LLMCallError(RuntimeError):
    """Raised when an LLM API request fails after exhausting retries."""


@dataclass
class LLMResponse:
    """Structured LLM response separating active API latency from rate-limit waits."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    api_latency_seconds: float = 0.0
    rate_limit_wait_seconds: float = 0.0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _extract_retry_after(error: Exception) -> float | None:
    """Extract server-suggested wait seconds from HTTP headers or error text."""
    response = getattr(error, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None)
        if headers and "retry-after" in headers:
            try:
                return max(0.5, float(headers["retry-after"]))
            except (TypeError, ValueError):
                pass

    msg = str(error)
    match_s = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    if match_s:
        return max(0.5, float(match_s.group(1)))
    match_ms = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*ms", msg, re.IGNORECASE)
    if match_ms:
        return max(0.5, float(match_ms.group(1)) / 1000.0)
    return None


def _is_rate_limit_error(error: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 rate-limit error."""
    status = getattr(error, "status_code", None)
    if status == 429:
        return True
    msg = str(error).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg


def _is_non_retryable_client_error(error: Exception) -> bool:
    """Return True for HTTP 4xx client errors (except 429/408) that won't succeed on retry."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
        return True
    return False


def _estimate_messages_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    """Conservative token estimate (~3.5 chars/token) for proactive TPM pacing."""
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if tools:
        total_chars += len(str(tools))
    return max(64, int(total_chars / 3.5) + 250)


class LLMClient:
    """Groq chat-completion wrapper that separates API latency from 429 backoff.

    Initializes the underlying Groq SDK with `max_retries=0` so hidden SDK sleeps
    never contaminate per-query latency measurements.
    """

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
        max_retries: int = 5,
        min_request_interval: float = 0.0,
        tpm_budget: int | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            from groq import Groq

            resolved_key = api_key or get_api_key()
            # Disable hidden SDK retries so rate-limit sleeps are tracked explicitly
            self._client = Groq(api_key=resolved_key, max_retries=0)
        self.max_retries = max_retries
        self.min_request_interval = min_request_interval
        self.tpm_budget = tpm_budget
        self._last_request_end: float = 0.0
        # Per-model sliding 60s token history: model -> deque[(timestamp, tokens)]
        self._token_window: dict[str, deque[tuple[float, int]]] = {}

    def _wait_for_tpm_budget(self, model: str, estimated_tokens: int) -> float:
        """Sleep OUTSIDE the API latency timer if approaching the per-minute token budget."""
        if not self.tpm_budget:
            return 0.0
        window = self._token_window.setdefault(model, deque())
        waited = 0.0
        while True:
            now = time.perf_counter()
            while window and (now - window[0][0]) >= 62.0:
                window.popleft()
            used = sum(toks for _, toks in window)
            if used + estimated_tokens <= self.tpm_budget or not window:
                return waited
            sleep_for = max(0.5, 62.0 - (now - window[0][0]))
            time.sleep(sleep_for)
            waited += sleep_for

    def _record_tokens(self, model: str, tokens: int) -> None:
        if not self.tpm_budget or tokens <= 0:
            return
        window = self._token_window.setdefault(model, deque())
        window.append((time.perf_counter(), tokens))

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion and return text, tool calls, and clean timing."""
        total_wait = 0.0
        retries = 0
        last_error: Exception | None = None

        # Optional proactive pacing between requests (NOT counted as API latency)
        if self.min_request_interval > 0 and self._last_request_end > 0:
            elapsed = time.perf_counter() - self._last_request_end
            if elapsed < self.min_request_interval:
                pace_sleep = self.min_request_interval - elapsed
                time.sleep(pace_sleep)
                total_wait += pace_sleep

        est_tokens = _estimate_messages_tokens(messages, tools)
        total_wait += self._wait_for_tpm_budget(model, est_tokens)

        for attempt in range(1, self.max_retries + 1):
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice or "auto"
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            if response_format:
                kwargs["response_format"] = response_format

            t0 = time.perf_counter()
            try:
                raw = self._client.chat.completions.create(**kwargs)
                api_latency = time.perf_counter() - t0
                self._last_request_end = time.perf_counter()

                msg = raw.choices[0].message
                content = (msg.content or "").strip()
                parsed_tool_calls: list[dict[str, Any]] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        parsed_tool_calls.append(
                            {
                                "id": tc.id,
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        )

                usage = getattr(raw, "usage", None)
                prompt_toks = getattr(usage, "prompt_tokens", 0) or 0
                comp_toks = getattr(usage, "completion_tokens", 0) or 0
                self._record_tokens(model, prompt_toks + comp_toks or est_tokens)

                return LLMResponse(
                    content=content,
                    tool_calls=parsed_tool_calls,
                    api_latency_seconds=round(api_latency, 4),
                    rate_limit_wait_seconds=round(total_wait, 4),
                    retries=retries,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                )
            except Exception as exc:
                last_error = exc
                if _is_non_retryable_client_error(exc) or attempt >= self.max_retries:
                    break
                retries += 1
                if _is_rate_limit_error(exc):
                    suggested = _extract_retry_after(exc)
                    wait = (suggested + 1.0) if suggested is not None else min(30.0, 2.0**attempt)
                else:
                    wait = min(16.0, 2.0 ** (attempt - 1))
                time.sleep(wait)
                total_wait += wait

        raise LLMCallError(
            f"Groq API call failed after {attempt} attempt(s): {type(last_error).__name__}: {last_error}"
        ) from last_error

    def complete(
        self,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Convenience wrapper for single-turn system + user prompts."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
        )
