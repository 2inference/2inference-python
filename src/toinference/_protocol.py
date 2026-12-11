from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, TypedDict
from uuid import UUID

import httpx2

FileInput = str | os.PathLike[str] | bytes | BinaryIO
Payload = dict[str, Any]


class Event(TypedDict):
    event: str
    data: Payload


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
    key = api_key or os.getenv("TWOINFERENCE_API_KEY") or os.getenv("API_KEY")
    if not key:
        raise ValueError("Supply api_key or set TWOINFERENCE_API_KEY")
    headers = {"Authorization": f"Bearer {key}"}
    if end_user_id is not None:
        headers["X-End-User-Id"] = end_user_id
    return headers


@contextmanager
def upload(file: FileInput) -> Iterator[dict]:
    if isinstance(file, (str, os.PathLike)):
        path = Path(file)
        with path.open("rb") as source:
            yield {"file": (path.name, source)}
    elif isinstance(file, bytes):
        yield {"file": ("audio", file)}
    else:
        name = getattr(file, "name", None)
        yield {"file": (Path(name).name if isinstance(name, str) else "audio", file)}


def poll_path(request_id: str | UUID, wait_seconds: int) -> str:
    if type(wait_seconds) is not int or not 0 <= wait_seconds <= 30:
        raise ValueError("wait_seconds must be an integer from 0 to 30")
    return f"/v1/jobs/{UUID(str(request_id))}"


def native_options(stream: bool, words: bool, fallback: bool) -> dict[str, str]:
    return {
        "output": "sse" if stream else "json",
        "word_timestamps": str(words).lower(),
        "allow_queue_fallback": str(fallback).lower(),
    }


def audio_options(
    model: str,
    stream: bool,
    language: str | None,
    response_format: str | None,
    temperature: float | None,
) -> dict[str, str]:
    data = {"model": model, "stream": str(stream).lower()}
    if language is not None:
        data["language"] = language
    if response_format is not None:
        data["response_format"] = response_format
    if temperature is not None:
        data["temperature"] = str(temperature)
    return data


class Decoder:
    """Decode named native events and data-only OpenAI-compatible events."""

    def __init__(self):
        self.name = ""
        self.lines: list[str] = []
        self.done = False

    def feed(self, line: str) -> Event | None:
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                self.name = value.removeprefix(" ")
            elif field == "data":
                self.lines.append(value.removeprefix(" "))
            return None
        name, self.name = self.name, ""
        if not self.lines:
            return None
        raw = "\n".join(self.lines)
        self.lines.clear()
        if raw == "[DONE]":
            self.done = True
            return None
        try:
            item = json.loads(raw)
        except ValueError as exc:
            raise ProtocolError("Malformed SSE JSON") from exc
        if not isinstance(item, dict):
            raise ProtocolError("Expected an SSE JSON object")
        name = name or item.get("type", "message")
        self.done = name in ("error", "final", "transcript.text.done")
        return {"event": name, "data": item}
