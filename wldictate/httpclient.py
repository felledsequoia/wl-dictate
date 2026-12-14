"""Small JSON-over-HTTPS client for the cloud and contextual backends.

Replaces the openai and anthropic SDKs (about 7 MB of the binary with
pydantic, httpx and their other dependencies). Standard library only.

Three calls cover every request the app makes:

- :func:`post_json`: one JSON request, one JSON reply.
- :func:`stream_sse`: one JSON request, a server-sent-events reply
  (chat completions and Anthropic messages with ``stream: true``).
- :func:`post_multipart`: a file upload (``/audio/transcriptions``).

:func:`with_retries` retries transient failures with jittered backoff.

All three run in Rust (``wldictate-engines::{http,sse}``, ureq on rustls);
bodies are serialized here with ``json.dumps`` so the bytes are unchanged.
Errors are :class:`HttpError`; the message never contains request headers,
so API keys do not reach logs or notifications.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from wldictate_native import (
    NativeHttpError,
    http_post_json,
    http_post_multipart,
    http_stream_sse,
)

from . import __version__

USER_AGENT = f"wl-dictate/{__version__}"
JSON_TYPE = "application/json"
#: Status codes worth one more try: timeout, conflict, rate limit, server.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
#: Backoff before retry n (0-based) is BASE * 2**n, plus up to JITTER of it.
RETRY_BASE_S = 0.5
RETRY_JITTER = 0.25
RETRY_MAX_S = 8.0
#: Longest error-body excerpt kept in the exception message.
ERROR_SNIPPET_CHARS = 300
SSE_DONE = "[DONE]"

T = TypeVar("T")


class HttpError(Exception):
    """A request failed: network error, timeout, or a non-2xx reply.

    ``status`` is None for network errors and timeouts.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status in RETRYABLE_STATUS


def post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """POST a JSON body and return the decoded JSON reply."""
    data = json.dumps(body).encode()
    try:
        return http_post_json(url, data, list((headers or {}).items()), timeout_s)
    except NativeHttpError as e:
        raise HttpError(*e.args) from None


def stream_sse(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """POST a JSON body and yield ``(event, json_data)`` for each SSE event.

    Ends at the stream's end or an OpenAI-style ``data: [DONE]``. Closing
    the generator early (cancel) closes the connection.
    """
    data = json.dumps(body).encode()
    try:
        stream = http_stream_sse(url, data, list((headers or {}).items()), timeout_s)
    except NativeHttpError as e:
        raise HttpError(*e.args) from None
    try:
        while True:
            try:
                item = next(stream)
            except StopIteration:
                return
            except NativeHttpError as e:
                raise HttpError(*e.args) from None
            yield item
    finally:
        stream.close()


def post_multipart(
    url: str,
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float,
) -> dict[str, Any]:
    """POST ``multipart/form-data`` and return the JSON reply.

    ``files`` maps a field name to ``(filename, content, content_type)``.
    """
    parts = [(name, fn, bytes(data), ct) for name, (fn, data, ct) in files.items()]
    try:
        return http_post_multipart(
            url, list(fields.items()), parts, list((headers or {}).items()), timeout_s
        )
    except NativeHttpError as e:
        raise HttpError(*e.args) from None


def with_retries(
    call: Callable[[], T],
    retries: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``call``; on a retryable :class:`HttpError` try again up to
    ``retries`` more times with exponential backoff plus jitter."""
    for attempt in range(retries + 1):
        try:
            return call()
        except HttpError as e:
            if attempt >= retries or not e.retryable:
                raise
            delay = min(RETRY_BASE_S * 2**attempt, RETRY_MAX_S)
            sleep(delay * (1 + random.uniform(0, RETRY_JITTER)))  # noqa: S311 (jitter, not crypto)
    raise AssertionError("unreachable")
