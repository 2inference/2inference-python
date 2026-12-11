from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import httpx2

FileInput = str | os.PathLike[str] | bytes | BinaryIO
Payload = dict[str, Any]


class ProtocolError(ValueError):
    """The service returned a response that does not match the API protocol."""


class APIError(httpx2.HTTPStatusError):
    """An HTTP failure, with the original response and service error code."""

    def __init__(self, response: httpx2.Response):
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        detail = body.get("error", body)
        if not isinstance(detail, dict):
            detail = {}
        self.code = detail.get("code")
        self.request_id = response.headers.get("X-Request-Id") or body.get("request_id")
        self.status_code = response.status_code
        message = detail.get("message") or response.reason_phrase
        super().__init__(
            f"{response.status_code} {message}",
            request=response.request,
            response=response,
        )


def checked(response: httpx2.Response) -> httpx2.Response:
    if not response.is_success:
        raise APIError(response)
    return response


def payload(response: httpx2.Response) -> Payload:
    body = checked(response).json()
    if not isinstance(body, dict):
        raise ProtocolError("Expected a JSON object")
    return body


def settings(api_key: str | None, end_user_id: str | None) -> dict[str, str]:
    key = api_key or os.getenv("TOINFERENCE_API_KEY") or os.getenv("API_KEY")
    if not key:
        raise ValueError("Supply api_key or set TOINFERENCE_API_KEY")
    headers = {"Authorization": f"Bearer {key}"}
    if end_user_id is not None:
        headers["X-End-User-Id"] = end_user_id
    return headers


@contextmanager
def upload(file: FileInput, *, fallback_name: str) -> Iterator[dict]:
    if isinstance(file, (str, os.PathLike)):
        path = Path(file)
        with path.open("rb") as source:
            yield {"file": (path.name, source)}
    elif isinstance(file, bytes):
        yield {"file": (fallback_name, file)}
    else:
        name = getattr(file, "name", None)
        yield {
            "file": (Path(name).name if isinstance(name, str) else fallback_name, file)
        }
